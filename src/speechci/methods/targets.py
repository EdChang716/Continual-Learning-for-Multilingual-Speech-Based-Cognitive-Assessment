"""Helpers shared by the domain-incremental LoRA ports."""

from peft.tuners.lora import Linear


def lora_targets(model):
    return [(name, module) for name, module in model.named_modules() if isinstance(module, Linear)]


def decoder_valid_mask(ids, eos_id, prompt_len=1):
    # Legacy prefix and padding both use EOS. Include the first content EOS.
    eos = ids.eq(eos_id)
    eos[:, :prompt_len] = False
    return eos.int().cumsum(1).sub(eos.int()).eq(0)
