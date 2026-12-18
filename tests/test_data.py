import pandas as pd
import pytest
import torch

from speechci.config import DATA
from speechci.data.manifest import inspect


def modify(toy, edit):
    root = toy.path.parents[1]
    file = root / "matched_transcripts" / "test_ovrlp10_matched.csv"
    df = pd.read_csv(file, dtype=str)
    edit(df)
    df.to_csv(file, index=False)
    inspect(root, tiny=True)


def test_manifest_and_chou_identity(toy):
    for split, n in zip(("train", "validation", "test"), (482, 160, 192)):
        assert sum(sum(a[:3]) for a in DATA["manifest"][split]["cohorts"].values()) == n
    zh = toy.rows("test", "ZH")
    assert zh.subject_id.nunique() == 1 and zh.participant_key.nunique() == 2
    assert set(zh.label) == {0, 1}
    assert set(toy.rows("test", "EN").label) == {0, 1, 2}
    assert not set(toy.rows("train").task) & set(DATA["excluded_delaware"])
    with pytest.raises(ValueError, match="Profile"):
        inspect(toy.path.parents[1])


@pytest.mark.parametrize(
    ("col", "val", "message"),
    [
        ("subgroup", "CI", "subgroup"),
        ("label", "CI", "Binary"),
        ("dataset", "Pitt", "Pitt"),
        ("task", "unknown", "task"),
        ("segment_id", "../sample", "Unsafe"),
        ("label_id", "1", "label_id"),
    ],
)
def test_bad_schema(toy, col, val, message):
    def edit(df):
        df.loc[0, col] = val

    with pytest.raises(ValueError, match=message):
        modify(toy, edit)


def test_leakage(toy):
    def edit(df):
        df.loc[df.recording_id == df.loc[0, "recording_id"], "subject_id"] = (
            toy.rows("train").iloc[0].subject_id
        )

    with pytest.raises(ValueError, match="leakage"):
        modify(toy, edit)


def test_duplicate_features(toy):
    def edit(df):
        df.loc[1, "segment_id"] = df.loc[0, "segment_id"].swapcase()

    with pytest.raises(ValueError, match="collision"):
        modify(toy, edit)


@pytest.mark.parametrize("problem", ["missing", "nan", "shape", "object"])
def test_bad_feature(toy, problem):
    path = toy.path / (toy.rows("train").segment_id.iloc[0] + ".pt")
    if problem == "missing":
        path.unlink()
    else:
        torch.save(
            {"nan": torch.full((8, 32), float("nan")), "shape": torch.zeros(8), "object": {}}[
                problem
            ],
            path,
        )
    with pytest.raises(ValueError, match="tensor"):
        inspect(toy.path.parents[1], tiny=True)


def test_nonempty_fixture_protected(toy):
    from speechci.data.fixture import generate

    with pytest.raises(ValueError):
        generate(toy.path.parents[1])
