"""Artificial, local-only input for exercising both branches on CPU."""

from pathlib import Path

import pandas as pd
import torch

from speechci.config import DATA, SPLITS

from .manifest import ALLOWED, TINY_SHAPE


def generate(root):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Fixture destination must be empty or new.")
    (root / "matched_transcripts").mkdir(parents=True)
    dest = root / "features" / "ovrlp10"
    dest.mkdir(parents=True)
    (root / ".speechci-fixture").write_text("synthetic-v1\n")
    rng = torch.Generator().manual_seed(317)
    for split in SPLITS:
        rows = []
        for name, support in ALLOWED.items():
            for label in sorted(support):
                copies = (
                    (5 if name == "Chou" else 4 if name == "Ivanova" else 3)
                    if split == "train"
                    else 1
                )
                for person in range(copies):
                    group = ["Control", "MCI", "AD"][label]
                    subject = f"sim-{split}-{person}-{label if name != 'Chou' else 0}"
                    tasks = DATA["tasks"][name][:1]
                    if name == "Delaware" and not person:
                        tasks = tasks + DATA["excluded_delaware"][:1]
                    for k, task in enumerate(tasks):
                        recording = f"{name}-{group}-{subject}-{k}"
                        for j in range(1 + (person == 0)):
                            sid = f"{recording}_seg{j}"
                            x = torch.randn(*TINY_SHAPE, generator=rng)
                            x[label] += 2
                            torch.save(x, dest / (sid + ".pt"))
                            rows.append(
                                dict(
                                    dataset=name,
                                    subject_id=subject,
                                    recording_id=recording,
                                    segment_id=sid,
                                    segment_index=j,
                                    task=task,
                                    label="Control" if not label else "CI",
                                    label_id=int(label != 0),
                                    subgroup=group,
                                    matched_transcript="sample " + ("la " * (j + 1)),
                                )
                            )
        pd.DataFrame(rows).to_csv(
            root / "matched_transcripts" / f"{split}_ovrlp10_matched.csv", index=False
        )
