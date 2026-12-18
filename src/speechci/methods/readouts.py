"""Fixed-feature classifiers and the representation-update diagnostic."""

import torch
from torch.nn import functional as F

from speechci.data.manifest import require


def hierarchy(frame):
    """Unit total mass within each corpus, nested down to each segment."""
    c = frame.groupby("dataset").label.transform("nunique")
    p = frame.groupby(["dataset", "label"]).participant_key.transform("nunique")
    r = frame.groupby("participant_key").recording_id.transform("nunique")
    s = frame.groupby(["dataset", "recording_id"]).segment_key.transform("size")
    return torch.tensor((1 / (c * p * r * s)).to_numpy(), dtype=torch.float64)


class Readout:
    def __init__(self, method, cfg, dim, seed, tiny):
        self.cfg = cfg
        self.ncm = method == "ncm"
        self.projection = None
        if "width" in cfg:
            gen = torch.Generator().manual_seed(seed + 1000003)
            full = torch.randn(dim, 32 if tiny else 10000, generator=gen, dtype=torch.float32)
            self.projection = full[:, : cfg["width"]].contiguous()
        self.state = {}

    def transform(self, z):
        if self.projection is None:
            return z.cpu().double()
        return torch.relu(z.cpu().float() @ self.projection).double()

    def update(self, z, frame):
        """Accumulate one arriving language. Per-corpus unit masses rescale together."""
        require(
            len(z) == len(frame) and frame.split.eq("train").all() and frame.lang.nunique() == 1,
            "Readout updates require a single TRAIN language.",
        )
        h = self.transform(z)
        y = F.one_hot(torch.tensor(frame.label.tolist()), 3).double()
        kind = self.cfg["weighting"]
        q = torch.ones(len(frame), dtype=torch.double)
        if kind == "equal_stage":
            q /= len(frame)
        elif kind == "hierarchy":
            q = hierarchy(frame)
        state = self.state
        state["n"] = state.get("n", 0) + len(frame)
        state["k"] = state.get("k", 0) + frame.dataset.nunique()
        state["stages"] = state.get("stages", 0) + 1
        weighted = h * q[:, None]
        c = weighted.T @ y
        state["C"] = state.get("C", 0) + c
        if self.ncm:
            state["mass"] = state.get("mass", 0) + q @ y
        else:
            # Keep only the sum. The N/K factor is common to all stored corpora.
            g = h.T @ weighted
            if "G" in state:
                state["G"].add_(g)
            else:
                state["G"] = g

    def solve(self):
        s = self.state
        if self.ncm:
            require((s["mass"] > 0).all(), "NCM needs all three source classes.")
            return F.normalize(s["C"] / s["mass"], dim=0)
        scale = {"hierarchy": s["n"] / s["k"], "unit": 1.0, "equal_stage": 1 / s["stages"]}[
            self.cfg["weighting"]
        ]
        g = (s["G"] + s["G"].T) * (scale / 2)
        c = s["C"] * scale
        if self.projection is None:
            g.diagonal().add_(self.cfg["penalty"])
            return torch.cholesky_solve(c, torch.linalg.cholesky(g))
        eig, v = torch.linalg.eigh(g)
        return v @ ((v.T @ c) / (eig.clamp_min(0) + self.cfg["penalty"])[:, None])

    def predict(self, z, w):
        h = self.transform(z)
        if self.ncm:
            h = F.normalize(h, dim=1)
        return (h @ w).softmax(1)
