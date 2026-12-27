"""Out-of-disease check, with no destination outcome calibration."""

from collections import defaultdict
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_rearrangement as m
from biotwinbench.simulators.telomere_respiratory import fit, loss

from . import robust
from . import sources as s
from .evaluate import clean, gain
from .survival import credit

LOCK = "25a58b0795b3c9265d2739387d1486b485686f14482c5fa3ff1366ad47fc543e"


def load(folder):
    if sha256((s.HERE / "TRANSFER.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Changed plan")
    files = s.fetch(folder)
    records = s.sheet(files["assay"], "Supplementary_Table_1.txt")
    d = {
        k: s.table(v, k == "spec")
        for k, v in files.items()
        if k not in ("assay", "uk", "clinical")
    }
    group = defaultdict(list)
    patients = set()
    for i, r in sorted(records.items()):
        if r[3] != "yes" or not d["spec"][i][0].startswith("Primary"):
            continue
        t = d["surv"].get(i)
        a = d["person"][i]
        if (
            not t
            or not t[3]
            or not t[4]
            or float(t[4]) <= 0
            or not a[6]
            or not d["pur"][i][0]
        ):
            continue
        project = d["proj"][i][0]
        name = "spain" if r[1] == "Lymph-CLL" else project + "/" + r[1]
        if a[0] in patients or (name == "spain") != (project == "CLLE-ES"):
            raise ValueError("Duplicate or overlapping cohort")
        patients.add(a[0])
        sig = np.array(d["sig"][i], float)
        if len(sig) != 48 or sig.min() < 0:
            raise ValueError("Invalid exposure")
        group[name].append(
            [
                float(t[4]),
                {"alive": 0, "deceased": 1}[t[3]],
                a[6],
                {"male": 1, "female": 0}[a[1]],
                *d["pur"][i][:2],
                r[13],
                sig.sum(),
                r[10],
                r[9],
            ]
        )
    eligible = {
        k: np.asarray(v, float)
        for k, v in group.items()
        if len(v) >= 30 and sum(r[1] for r in v) >= 10
    }
    if len(eligible) != 15 or len(eligible["spain"]) != 87:
        raise ValueError("Eligibility")
    return eligible


class Group:
    def __init__(self, v):
        t, d, age, male, purity, ploidy, breaks, sub, host, tumor = v.T
        self.n = len(v)
        self.events = int(d.sum())
        self.i, self.j = np.where((t[:, None] < t[None, :]) & (d[:, None] == 1))
        x = np.column_stack(
            [
                m.rank(age),
                male,
                m.rank(purity),
                m.rank(ploidy),
                m.rank(breaks),
                m.rank(sub),
                m.rank(host),
                m.rank(tumor),
            ]
        )
        self.z = np.column_stack([x, x[:, 5] ** 2, x[:, 7] ** 2, x[:, 5] * x[:, 7]])
        self.pairs = self.z[self.i] - self.z[self.j]

    def sample(self, rng):
        for _ in range(100):
            w = robust.draw(self.n, rng) if rng else np.ones(self.n)
            v = w[self.i] * w[self.j]
            if v.sum() > 0:
                return w, v
        raise ValueError("No supported comparisons")

    def fit(self, p, rng):
        w, v = self.sample(rng)
        spread = np.sqrt(
            np.average(
                (self.z - np.average(self.z, weights=w, axis=0)) ** 2, weights=w, axis=0
            )
        )
        out = np.zeros((11, 4))
        for j in range(4):
            ix = list(range(8 if j < 2 else 10)) + ([10] if j % 2 else [])
            scale = np.where(spread[ix] < 1e-10, 1, spread[ix])
            out[ix, j] = fit(self.pairs[:, ix] / scale, v, p) / scale
        return out


def changes(v):
    return {
        "main": gain(v[1], v[0]),
        "curve": gain(v[3], v[2]),
        "chance": gain(v[1], np.log(2)),
    }


def evaluate(source, tests, p=0.3, rng=None):
    b = source.fit(p, rng)
    out = {}
    values = []
    for k, t in tests.items():
        z = t.pairs @ b
        _, w = t.sample(rng)
        v = (w @ loss(z)) / w.sum()
        values.append(v)
        if rng is None:
            out[k] = {
                "n": t.n,
                "events": t.events,
                "loss": v,
                "c": [credit(x) for x in z.T],
                "gains": changes(v),
            }
    avg = np.mean(values, axis=0)
    if rng is not None:
        return list(changes(avg).values())
    omit = [changes((avg * len(values) - v) / (len(values) - 1)) for v in values]
    return {
        "groups": out,
        "weights": b.T,
        "loss": avg,
        "gains": changes(avg),
        "minimum": {k: min(r[k] for r in omit) for k in changes(avg)},
        "improved": {
            k: sum(int(r["gains"][k] > 0) for r in out.values()) for k in changes(avg)
        },
    }


def specificity(es):
    b = m.Batch(es, "spain")
    known = es[:, 6] >= 0
    t, d = es[known, 5:7].T
    n = len(t)
    i, j = np.where((t[:, None] < t[None, :]) & (d[:, None] == 1))
    parts = list(robust.blocks(m.split(n, 29552), i, j))
    x = np.column_stack([b.context, b.base, b.y, b.h, b.t])
    other = {
        "sub": b.sub,
        "age": b.context[:, 0],
        "sex": b.context[:, 1],
        "purity": b.context[:, -2],
        "ploidy": b.context[:, -1],
        "comparison": b.h,
        "sbs9": b.base[:, 1],
        "breakpoints": b.y,
    }
    extra = {k: q * b.t for k, q in other.items()}
    extra.update(sub_host=b.sub * b.h, squares=np.column_stack([b.sub**2, b.t**2]))

    def value(u):
        return loss(robust.score(u[known], 0.3, np.ones(n), i, j, parts)).mean()

    ref = value(x)
    return {k: gain(value(np.column_stack([x, v])), ref) for k, v in extra.items()}


def run(folder, es):
    cohorts = {k: Group(v) for k, v in load(folder).items()}
    source = cohorts.pop("spain")
    out = evaluate(source, cohorts)
    out["plan"] = LOCK
    out["specificity"] = specificity(es)
    out["sensitivity"] = {
        str(p): evaluate(source, cohorts, p)["gains"] for p in (0.03, 1.0, 3.0)
    }
    rng = np.random.default_rng(22367)
    draws = [evaluate(source, cohorts, rng=rng) for _ in range(500)]
    out["ranges"] = dict(
        zip(out["gains"], np.quantile(draws, [0.025, 0.975], axis=0).T, strict=True)
    )
    return clean(out)
