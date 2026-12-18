import pytest
import torch

from speechci.config import recipe
from speechci.methods.distillation import feature_kd_loss, lwf_loss
from speechci.methods.ewc import consolidate_fisher, ewc_penalty
from speechci.methods.memory import Memory, retain, vrex_loss
from speechci.methods.readouts import Readout, hierarchy
from speechci.methods.smart import CONFIG, SmartScheduler
from speechci.models.whisper import Batches, Classifier
from speechci.plan import plan
from speechci.training.state import base


def test_grid():
    jobs = plan("report", [7])
    assert len(jobs) == len({j.key for j in jobs}) == 77
    for i, j in enumerate(jobs):
        if j.parent:
            assert j.parent in jobs[:i]
        if j.architecture == "encoder":
            assert j.method in ("source", "seq", "ranpac", "weighted_ranpac", "derpp")
    assert len([j for j in jobs if j.policy == "refreshed"]) == 6
    assert len([j for j in jobs if j.method == "source"]) == 8
    with pytest.raises(ValueError):
        plan("encoder", [7], ["lwf"])


def test_replay(toy):
    train = toy.rows("train", "EN")
    r = retain(train, 7, 0, 10)
    assert r.participant_key.nunique() == 1
    assert set(r.segment_key) == set(
        train[train.participant_key.isin(r.participant_key)].segment_key
    )
    assert r.equals(retain(train, 7, 0, 10))
    memory = Memory(r.iloc[:0])
    logits = torch.ones(len(r), 3)
    memory.append(r, logits)
    logits.zero_()
    assert (memory.target(r, "cpu") == 1).all()
    with pytest.raises(ValueError):
        memory.append(r)
    with pytest.raises(ValueError):
        retain(toy.rows("test"), 7, 0, 10)
    current = toy.rows("train", "ES")
    visits = set()
    for cur, old in memory.pairs(current, 7, 0):
        assert len(cur) == 3 and len(old) == 1
        assert old.segment_key.iloc[0] in memory.logits
        visits.update(cur.segment_key)
    assert visits == set(current.segment_key)


def test_matched_projection_and_weighting(toy):
    frame = toy.rows("train", "EN")
    q = hierarchy(frame)
    assert q.sum().item() == pytest.approx(2.0)
    for _, sub in frame.groupby("dataset"):
        assert q[sub.index].sum().item() == pytest.approx(1.0)
        for _, y in sub.groupby("label"):
            weights = [float(q[p.index].sum()) for _, p in y.groupby("participant_key")]
            assert max(weights) == pytest.approx(min(weights))
    a, b, c = [
        Readout(m, recipe(m, "EN", True), 6, 7, True)
        for m in ("weighted_ranpac", "matched_ranpac", "ranpac")
    ]
    assert torch.equal(a.projection, b.projection)
    assert torch.equal(c.projection, a.projection[:, :24])
    z = torch.randn(len(frame), 6)
    a.update(z, frame)
    b.update(z, frame)
    assert not torch.allclose(a.solve(), b.solve())
    # Direct weighted batch solution after a second language must match accumulated G,C.
    es = toy.rows("train", "ES")
    z2 = torch.randn(len(es), 6)
    a.update(z2, es)
    h = a.transform(torch.cat([z, z2]))
    weights = torch.cat([q, hierarchy(es)])[:, None] * len(h) / 3
    y = torch.nn.functional.one_hot(
        torch.tensor(frame.label.tolist() + es.label.tolist()), 3
    ).double()
    expected = torch.linalg.solve(h.T @ (weights * h) + torch.eye(h.shape[1]), h.T @ (weights * y))
    torch.testing.assert_close(a.solve(), expected)
    with pytest.raises(ValueError):
        a.update(z, toy.rows("test", "EN"))


def test_logits_and_regularizers():
    a = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, -1.0]])
    b = a.clone()
    b[:, 2] += 4
    assert lwf_loss(a, b) > 0
    assert feature_kd_loss(a, a * 2, torch.tensor([0, 1]), {0: 0.5, 1: 0.5}) < 1e-7
    m = torch.nn.Linear(1, 1, bias=False)
    f = {"weight": torch.ones(1, 1)}
    assert consolidate_fisher(f, f, 0.9)["weight"].item() == pytest.approx(1.9)
    assert ewc_penalty(m, {"weight": m.weight.detach() + 2}, f, 3.0).item() == pytest.approx(6.0)
    config = recipe("vrex", "EN", False)
    labels = [torch.tensor([0, 1])] * 2
    early = vrex_loss([a, b], labels, [b], 99, config)
    assert vrex_loss([a, b], labels, [b], 100, config) > early
    assert vrex_loss([a, b], labels, [b + 1], 99, config) - early == pytest.approx(3.0)
    s = SmartScheduler(CONFIG, 100)
    s.observe(torch.tensor([4.0]), torch.tensor([1.0]))
    assert s.maybe_update(49, 1.0) is None
    s.maybe_update(50, 1.0)
    assert s.lam > CONFIG["tau"]


def test_modes_and_audio_ablation(toy):
    for arch in ("drf", "encoder"):
        model = Classifier(arch, "EN", 7, True)
        x, t, _, _ = Batches(toy, arch, "cpu").pack(toy.rows("train").iloc[:2])
        if arch == "encoder":
            assert not t.numel() and not hasattr(
                model.speech_transformer.get_base_model(), "decoder"
            )
        for scope in ("all", "lora", "post"):
            model.scope(scope)
            model.train_mode(scope)
            for n, p in model.named_parameters():
                if base(n):
                    assert not p.requires_grad
                elif "lora_" in n:
                    assert p.requires_grad == (scope != "post")
                else:
                    assert p.requires_grad == (scope != "lora")
        assert model(x, t).shape == (2, 3)
