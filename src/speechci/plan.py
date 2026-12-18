"""Generate only the evaluated cells. Dependencies are also ordinary runs."""

from dataclasses import asdict, dataclass, replace

from speechci.config import READOUT
from speechci.config import REPORT as R

PRIMARY = R["orders"][0]
REPLAY = set(R["budget_methods"] + ["vrex"])
PROFILES = ("core", "main", "orders", "encoder", "budgets", "scopes", "matched", "drift", "report")


@dataclass(frozen=True)
class Job:
    seed: int
    method: str
    order: str = PRIMARY
    architecture: str = "drf"
    scope: str = "all"
    budget: int = 0
    policy: str = "native"

    @property
    def source(self):
        return self.order.split("-")[0]

    @property
    def stages(self):
        return self.order.split("-")

    @property
    def key(self):
        return f"{self.architecture}/{self.order}/{self.method}-{self.scope}-p{self.budget}-{self.policy}/s{self.seed}"

    @property
    def parent(self):
        if self.method == "source":
            return None
        if self.policy != "native":
            return replace(self, method="seq", policy="native")
        return Job(self.seed, "source", self.source, self.architecture)

    def describe(self):
        return {
            **asdict(self),
            "key": self.key,
            "requires": self.parent.key if self.parent else None,
        }

    @property
    def analytic(self):
        return self.method in READOUT


def matrix(seed, profile):
    if profile not in PROFILES:
        raise ValueError("Unknown profile.")
    for arch in R["architectures"]:
        if arch == "encoder" and profile not in ("report", "encoder"):
            continue
        if profile == "encoder" and arch != "encoder":
            continue
        if profile in ("core", "main", "orders", "report", "encoder"):
            for ref in R["references"]:
                yield Job(seed, "source", ref, arch)
            for order in R["orders"] if profile in ("orders", "report", "encoder") else [PRIMARY]:
                methods = R["core"]
                if arch == "drf" and order == PRIMARY and profile in ("main", "report"):
                    methods = methods + R["additional_main"]
                for method in methods:
                    yield Job(seed, method, order, arch, budget=10 if method in REPLAY else 0)
    if profile in ("budgets", "report"):
        for method in R["budget_methods"]:
            for pct in R["budgets"]:
                yield Job(seed, method, budget=pct)
    if profile in ("matched", "report"):
        for method in ("matched_ranpac", "weighted_ranpac"):
            yield Job(seed, method)
    if profile in ("scopes", "report"):
        for scope in R["scopes"]:
            for method in R["scope_methods"]:
                yield Job(seed, method, scope=scope, budget=10 if method in REPLAY else 0)
    if profile in ("drift", "report"):
        for method in R["drift_readouts"]:
            yield Job(seed, method)
            for scope in R["scopes"]:
                for policy in R["policies"]:
                    yield Job(seed, method, scope=scope, policy=policy)


def plan(profile, seeds, methods=None, orders=None):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not all(type(s) is int and 0 <= s < 2**32 for s in seeds)
    ):
        raise ValueError("Give unique unsigned 32-bit seeds.")
    selected = {}

    def include(job):
        if job.parent:
            include(job.parent)
        selected[job.key] = job

    found = set()
    for seed in seeds:
        for job in matrix(seed, profile):
            if methods and job.method not in methods:
                continue
            if orders and job.order not in orders:
                continue
            found.add(job.method)
            include(job)
    if not selected or (methods and set(methods) - found):
        raise ValueError("Empty or unsupported selection for this profile.")
    return list(selected.values())
