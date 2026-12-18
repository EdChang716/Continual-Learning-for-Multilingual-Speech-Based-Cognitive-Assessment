"""Read an authorized v1 tree without changing any split, text or feature."""

import hashlib
import stat
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from speechci.config import DATA, LANGUAGES, SPLITS, digest, token

FIELDS = [
    "dataset",
    "task",
    "subject_id",
    "recording_id",
    "segment_id",
    "label",
    "subgroup",
    "matched_transcript",
]
LABELS = {"Control": 0, "HC": 0, "MCI": 1, "AD": 2, "ADRD": 2}
ALLOWED = {"Delaware": {0, 1}, "ADReSSo": {0, 2}, "Chou": {0, 1}, "Ivanova": {0, 1, 2}}
TINY_SHAPE = (8, 32)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def local_file(path):
    # Avoid hydrating cloud-only placeholders on platforms that expose file flags.
    flags = getattr(Path(path).stat(), "st_flags", 0)
    require(
        not flags & getattr(stat, "SF_DATALESS", 0x40000000),
        "Cloud placeholder detected. Use a fully local data root.",
    )


def read_csv(path):
    local_file(path)
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except Exception:
        raise ValueError(
            "Unreadable CSV. Check file presence, quoting and UTF-8 encoding."
        ) from None


def load_tensor(path, shape):
    local_file(path)
    try:
        x = torch.load(path, map_location="cpu", weights_only=True)
        require(
            isinstance(x, torch.Tensor)
            and x.layout == torch.strided
            and x.is_floating_point()
            and tuple(x.shape) == shape
            and torch.isfinite(x).all().item(),
            "invalid",
        )
        return x.float()
    except Exception:
        raise ValueError(
            f"Expected a readable, finite floating-point tensor of shape {shape}."
        ) from None


def canonical(frame):
    return token(frame[FIELDS].values.tolist())


def normalize(raw):
    if "segment_id" not in raw and "id" in raw:
        raw = raw.rename(columns={"id": "segment_id"})
    elif "id" in raw:
        require(raw.id.equals(raw.segment_id), "Conflicting segment aliases.")
    if "recording_id" not in raw and "segment_id" in raw:
        suffix = r"[_-]?seg(?:ment)?[_-]?\d+$"
        require(
            raw.segment_id.str.contains(suffix).all(),
            "Missing recording_id and ambiguous segment suffix.",
        )
        raw["recording_id"] = raw.segment_id.str.replace(suffix, "", regex=True)
    require(set(FIELDS) <= set(raw), "Missing required CSV columns. See docs/data.md.")
    require(
        not raw.dataset.eq("Pitt").any(), "Pitt detected. Use ADReSSo data v1 in a separate tree."
    )
    require(set(raw.dataset) == set(ALLOWED), "Expected all four v1 corpora in every split.")
    for key in FIELDS[:-1]:
        require(
            raw[key].str.strip().ne("").all()
            and not raw[key].str.contains("::", regex=False).any(),
            f"Empty or ambiguous {key}.",
        )
    require(raw.segment_id.str.fullmatch(r"[A-Za-z0-9_.-]+").all(), "Unsafe segment filename.")
    numeric = raw.subgroup.map(LABELS)
    require(
        numeric.notna().all(), "Unknown subgroup. Binary CI cannot identify a three-way diagnosis."
    )
    for name, slice_ in raw.groupby("dataset"):
        tasks = set(DATA["tasks"][name])
        extra = set(DATA["excluded_delaware"]) if name == "Delaware" else set()
        require(
            tasks.intersection(slice_.task) and set(slice_.task) <= tasks | extra,
            "Unexpected or missing task.",
        )
        require(
            set(numeric.loc[slice_.index]) <= ALLOWED[name], "Diagnosis outside corpus support."
        )
    require(
        raw.label.eq(numeric.eq(0).map({True: "Control", False: "CI"})).all(),
        "Binary label conflicts with subgroup.",
    )
    if "label_id" in raw:
        require(
            raw.label_id.eq(numeric.gt(0).astype(int).astype(str)).all(),
            "Binary label_id conflicts with subgroup.",
        )
    return raw


def prepare(raw, split):
    use = raw.loc[~raw.task.isin(DATA["excluded_delaware"]), FIELDS].copy().reset_index(drop=True)
    use["label"] = use.subgroup.map(LABELS).astype(int)
    use["lang"] = use.dataset.map(DATA["languages"])
    use["participant_key"] = use.dataset + "::" + use.subject_id
    chou = use.dataset.eq("Chou")
    use.loc[chou, "participant_key"] += "::" + use.loc[chou, "subgroup"]
    use["segment_key"] = use.dataset + "::" + use.segment_id
    use["split"] = split
    require(
        use.groupby("participant_key").label.nunique().max() == 1, "Participant label conflict."
    )
    require(
        use.groupby(["dataset", "recording_id"]).participant_key.nunique().max() == 1,
        "Recording collision.",
    )
    return use


@dataclass
class Inventory:
    path: Path
    splits: dict
    summary: dict
    tiny: bool

    def rows(self, split, lang=None):
        x = self.splits[split]
        return x if lang in (None, "joint") else x[x.lang == lang].reset_index(drop=True)

    def tensor(self, sid):
        return load_tensor(
            self.path / (sid + ".pt"), TINY_SHAPE if self.tiny else tuple(DATA["shape"])
        )


def inspect(root, *, tiny=False, features=True):
    root = Path(root)
    require(
        (root / ".speechci-fixture").exists() == tiny,
        "Profile mismatch. Use --tiny only with a generated fixture.",
    )
    trees = {}
    checks = {}
    path = root / "features" / "ovrlp10"
    seen = set()
    people = set()
    recordings = set()
    for split in SPLITS:
        file = root / "matched_transcripts" / f"{split}_ovrlp10_matched.csv"
        require(file.is_file(), f"Missing {split} CSV. Check the data root.")
        raw = normalize(read_csv(file))
        if tiny:
            require(
                raw.subject_id.str.startswith("sim-").all(),
                "Tiny inputs must use fixture identities.",
            )
        ids = set(raw.segment_id.str.casefold())
        require(len(ids) == len(raw) and not ids & seen, "Duplicate segment or filename collision.")
        seen.update(ids)
        frame = trees[split] = prepare(raw, split)
        current = set(frame.participant_key)
        require(not current & people, "Participant leakage between splits.")
        people.update(current)
        recs = set(zip(frame.dataset, frame.recording_id))
        require(not recs & recordings, "Recording leakage between splits.")
        recordings.update(recs)
        cohorts = {}
        for name, sub in frame.groupby("dataset"):
            counts = sub.drop_duplicates("participant_key").label.value_counts()
            cohorts[name] = [int(counts.get(i, 0)) for i in range(3)] + [len(sub)]
        checks[split] = dict(
            raw=len(raw),
            segments=len(frame),
            participants=len(current),
            cohorts=cohorts,
            recordings=frame.groupby("dataset").recording_id.nunique().to_dict(),
            language_n={
                k: frame.loc[frame.lang == k, "participant_key"].nunique() for k in LANGUAGES
            },
            blank_matched=int(frame.matched_transcript.str.strip().eq("").sum()),
            csv_sha256=digest(file),
            content_sha256=canonical(raw),
        )
    # Check identity only after structural and leakage checks for actionable error messages.
    if not tiny:
        for split, x in checks.items():
            target = DATA["manifest"][split]
            require(
                x["raw"] == target["segments"] and x["cohorts"] == target["cohorts"],
                f"{split} counts differ from the final cohort manifest.",
            )
            require(
                x["content_sha256"] == target["content_sha256"],
                f"{split} content or row order differs from v1. Restore the authorized release.",
            )
            x["byte_match"] = x["csv_sha256"] == target["sha256"]
    summary = dict(
        profile="tiny" if tiny else "report",
        participants=len(people),
        splits=checks,
        split_hash=token([x["content_sha256"] for x in checks.values()]),
    )
    inv = Inventory(path, trees, summary, tiny)
    if features:
        require(path.is_dir(), "Missing features/ovrlp10. Check extraction depth.")
        segments = [sid for frame in trees.values() for sid in frame.segment_id]
        missing = sum(not (path / (sid + ".pt")).is_file() for sid in segments)
        require(not missing, f"Missing {missing} eligible tensor(s). Check feature archive.")
        sha = hashlib.sha256()
        for sid in segments:
            tensor = inv.tensor(sid)
            sha.update(tensor.contiguous().numpy().tobytes())
        summary.update(
            verified_features=len(segments), feature_hash=sha.hexdigest(), shape=list(tensor.shape)
        )
    return inv
