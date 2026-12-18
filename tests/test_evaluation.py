import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from speechci.evaluation.metrics import (
    attach,
    outcomes,
    people,
    read_predictions,
    score,
    validation,
)
from speechci.plan import Job
from speechci.reporting.aggregate import interval, paired


def test_ad_unmasked_and_auc():
    frame = pd.DataFrame({"label": [0, 1], "HC": [0.7, 0.1], "MCI": [0.2, 0.3], "AD": [0.1, 0.6]})
    assert score(frame)["f1"] == pytest.approx(50)
    assert score(frame)["auc"] == pytest.approx(100)
    frame["HC"] = [0.25, 0.25]
    frame["MCI"] = [0.25, 0.25]
    frame["AD"] = [0.5, 0.5]
    assert score(frame)["auc"] == 50
    assert score(frame)["f1"] == 0


def test_validation_and_test_support_differ(toy):
    zh = toy.rows("test", "ZH")
    p = np.array([[0.7, 0.2, 0.1] if label == 0 else [0.1, 0.1, 0.8] for label in zh.label])
    assert validation(zh, p, "participant") == pytest.approx(1 / 3)
    assert score(people(attach(zh, p)))["f1"] == 50


def test_segmean_across_recordings():
    x = pd.DataFrame(
        dict(
            participant_key=["example"] * 3,
            lang=["EN"] * 3,
            label=[0] * 3,
            recording_id=["one", "one", "two"],
            HC=[0.8, 0.8, 0.03],
            MCI=[0.2, 0.2, 0.97],
            AD=[0.0, 0.0, 0.0],
        )
    )
    assert people(x).HC.iloc[0] == pytest.approx(1.63 / 3)
    assert score(people(x))["f1"] == 100


def test_import_rejoins_metadata(toy, tmp_path):
    zh = toy.rows("test", "ZH")
    path = tmp_path / "archive.csv"
    x = zh[["segment_id", "label"]].rename(columns={"segment_id": "id"}).assign(C=0.2, MCI=0.8)
    x.iloc[::-1].to_csv(path, index=False)
    job = Job(7, "source", "ZH")
    z = read_predictions(path, toy.rows("test"), job)
    assert z.participant_key.tolist() == zh.participant_key.tolist()
    with pytest.raises(ValueError):
        read_predictions(path, toy.rows("test"), Job(7, "seq"))
    for bad in (x.assign(C=0.4), x.assign(label=2), x.iloc[1:], pd.concat([x, x])):
        bad.to_csv(path, index=False)
        with pytest.raises(ValueError):
            read_predictions(path, toy.rows("test"), job)


def test_transfer_uses_own_baseline():
    def stage(a, b, c):
        return dict(
            EN=dict(f1=a, ad_f1=a, ad_recall=a, auc=a),
            ES=dict(f1=b, ad_f1=b, ad_recall=b, auc=b),
            ZH=dict(f1=c, auc=c),
            equal_f1=(a + b + c) / 3,
            pooled=dict(f1=52, auc=80),
        )

    m = outcomes(Job(1, "ranpac"), [stage(80, 35, 20), stage(60, 50, 25), stage(65, 45, 55)])
    assert m["zero_shot_fwt"] == 5 and m["bwt"] == -10
    assert m["arrival"]["ZH"]["gain"] == 30 and m["arrival"]["ES"]["after"] == 50
    assert m["mandarin_update"]["EN"]["ad_recall_change"] == 5
    assert m["mandarin_update"]["ES"]["ad_f1_change"] == -5
    assert m["pooled_f1"] != m["equal_f1"]


def test_confidence_intervals():
    x = {1: 1.0, 7: 2.0, 123: 3.0, 200: 4.0, 248: 5.0}
    assert interval(x)["half"] == pytest.approx(
        t.ppf(0.975, 4) * np.std(list(x.values()), ddof=1) / np.sqrt(5)
    )
    assert paired(x, {k: v - 5 for k, v in reversed(list(x.items()))})["half"] == 0
    assert interval({7: 0.0})["half"] is None
    with pytest.raises(ValueError):
        paired(x, {1: 1.0})
