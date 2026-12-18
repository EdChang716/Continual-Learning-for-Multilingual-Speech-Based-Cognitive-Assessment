"""Whisper-DRF and its audio ablation. The tiny model uses the same forward path."""

import random

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import WhisperConfig, WhisperModel, WhisperTokenizer

from speechci.config import MODEL, source_config
from speechci.data.manifest import TINY_SHAPE


def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def backbone(tiny):
    if not tiny:
        return WhisperModel.from_pretrained(MODEL["checkpoint"], revision=MODEL["revision"])
    bins, frames = TINY_SHAPE
    # A repeatable stand-in for pretrained parameters, independent of the trial seed.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(678)
        return WhisperModel(
            WhisperConfig(
                vocab_size=258,
                num_mel_bins=bins,
                d_model=16,
                encoder_layers=2,
                decoder_layers=2,
                encoder_attention_heads=2,
                decoder_attention_heads=2,
                encoder_ffn_dim=32,
                decoder_ffn_dim=32,
                max_source_positions=frames // 2,
                max_target_positions=32,
                pad_token_id=0,
                bos_token_id=0,
                eos_token_id=0,
                decoder_start_token_id=1,
            )
        )


def targets(base, top, encoder_only):
    names = []
    for side in ["encoder"] if encoder_only else ["encoder", "decoder"]:
        depth = len(getattr(base, side).layers)
        for i in range(depth - top, depth):
            stem = f"{side}.layers.{i}."
            for block in ["self_attn"] if side == "encoder" else ["self_attn", "encoder_attn"]:
                names.extend(stem + block + "." + p + "_proj" for p in ("q", "k", "v", "out"))
            names.extend([stem + "fc1", stem + "fc2"])
    return names


class Classifier(nn.Module):
    def __init__(self, architecture, source, seed, tiny=False):
        super().__init__()
        reset(seed)
        cfg = source_config(source, tiny)
        self.audio = architecture == "encoder"
        base = backbone(tiny)
        dim = base.config.d_model
        if self.audio:
            del base.decoder
        self.speech_transformer = get_peft_model(
            base,
            LoraConfig(
                r=cfg["rank"],
                lora_alpha=cfg["alpha"],
                lora_dropout=cfg["lora_dropout"],
                task_type=TaskType.FEATURE_EXTRACTION,
                bias="none",
                target_modules=targets(base, cfg["top"], self.audio),
            ),
        )
        self.enc_layer_weights = nn.Parameter(torch.zeros(cfg["mix"]))
        if not self.audio:
            self.dec_layer_weights = nn.Parameter(torch.zeros(cfg["mix"]))
        self.W_enc = nn.Linear(dim, dim)
        self.v_enc = nn.Linear(dim, 1, bias=False)
        if not self.audio:
            self.W_dec = nn.Linear(dim, dim)
            self.v_dec = nn.Linear(dim, 1, bias=False)
            # Each pooled stream is one token. The softmax has a single key.
            self.cross_attn_enc_to_dec = nn.MultiheadAttention(
                dim, cfg["heads"], cfg["dropout"], batch_first=True
            )
            self.cross_attn_dec_to_enc = nn.MultiheadAttention(
                dim, cfg["heads"], cfg["dropout"], batch_first=True
            )
        self.width = dim if self.audio else dim * 2
        self.cross_fusion_head = nn.Sequential(
            nn.Linear(self.width, cfg["hidden"]),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(cfg["hidden"], cfg["outputs"]),
        )

    @staticmethod
    def pool(layers, mix, W, v):
        h = (torch.stack(layers[-len(mix) :]) * mix.softmax(0)[:, None, None, None]).sum(0)
        return (h * v(torch.tanh(W(h))).softmax(1)).sum(1)

    def extract_z(self, features, ids):
        base = self.speech_transformer.get_base_model()
        kwargs = dict(input_features=features, output_hidden_states=True, return_dict=True)
        if self.audio:
            if ids.numel():
                raise ValueError("Encoder-only does not accept tokens.")
            enc = base.encoder(**kwargs)
            return self.pool(enc.hidden_states, self.enc_layer_weights, self.W_enc, self.v_enc)
        out = base(**kwargs, decoder_input_ids=ids, use_cache=False)
        enc = self.pool(out.encoder_hidden_states, self.enc_layer_weights, self.W_enc, self.v_enc)[
            :, None
        ]
        dec = self.pool(out.decoder_hidden_states, self.dec_layer_weights, self.W_dec, self.v_dec)[
            :, None
        ]
        return torch.cat(
            [
                self.cross_attn_enc_to_dec(enc, dec, dec)[0][:, 0],
                self.cross_attn_dec_to_enc(dec, enc, enc)[0][:, 0],
            ],
            1,
        )

    def project_z(self, z):
        return self.cross_fusion_head[1](self.cross_fusion_head[0](z))

    def classify_z(self, z):
        return self.cross_fusion_head(z)

    def forward(self, features, ids, return_embedding=False):
        z = self.extract_z(features, ids)
        logits = self.classify_z(z)
        return (logits, z) if return_embedding else logits

    def scope(self, scope):
        for name, p in self.named_parameters():
            backbone = name.startswith("speech_transformer.")
            p.requires_grad_(("lora_" in name and scope != "post") if backbone else scope != "lora")

    def train_mode(self, scope):
        self.eval()
        if scope != "lora":
            for name, child in self.named_children():
                if name != "speech_transformer":
                    child.train()
        if scope != "post":
            for name, module in self.speech_transformer.named_modules():
                if "lora_dropout" in name:
                    module.train()


class Batches:
    def __init__(self, inventory, architecture, device):
        self.inv = inventory
        self.audio = architecture == "encoder"
        self.device = device
        self.tokenizer = (
            None
            if inventory.tiny or self.audio
            else WhisperTokenizer.from_pretrained(MODEL["checkpoint"], revision=MODEL["revision"])
        )
        self.eos = self.tokenizer.eos_token_id if self.tokenizer else 0

    def tokens(self, frame):
        if self.audio:
            return torch.empty((len(frame), 0), dtype=torch.long)
        texts = [MODEL["prompt"] + (x if x.strip() else "") for x in frame.matched_transcript]
        if self.tokenizer:
            rows = self.tokenizer(texts, add_special_tokens=False, padding=False)["input_ids"]
            limit, bos = 448, self.tokenizer.bos_token_id
        else:
            rows = [[b + 2 for b in x.encode()] for x in texts]
            limit, bos = 32, 0
        seqs = [torch.tensor([bos] + x[: limit - 2] + [self.eos]) for x in rows]
        return nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=self.eos)

    def pack(self, frame):
        x = torch.stack([self.inv.tensor(sid) for sid in frame.segment_id])
        y = torch.tensor(frame.label.tolist(), dtype=torch.long)
        return (
            x.to(self.device),
            self.tokens(frame).to(self.device),
            y.to(self.device),
            frame.segment_key.tolist(),
        )

    def stream(self, frame, size=2):
        for i in range(0, len(frame), size):
            yield self.pack(frame.iloc[i : i + size])


@torch.no_grad()
def infer(model, batches, frame, *, output="prob", size=2):
    model.eval()
    out = []
    for x, t, _, _ in batches.stream(frame, size):
        if output in ("z", "h"):
            val = model.extract_z(x, t)
            if output == "h":
                val = model.project_z(val)
        else:
            val = model(x, t).float()
            if output == "prob":
                val = val.softmax(1)
        out.append(val.detach().cpu())
    return torch.cat(out)
