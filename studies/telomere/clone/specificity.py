"""Compare all fractions without selecting a replacement on test scores."""

from hashlib import sha256

import numpy as np

from . import audit, joins, sources
from . import signature as s

PLAN = "03d92c70dff2f8215eaa7cd4dfa55b27ef77c8011f76d3d9e9383dc1d5483e15"


def local(data):
    x, y, z, g, _ = data
    err = np.empty((len(y), 2))
    for i, test in enumerate(s.folds(g, 55401)):
        for j, feature in enumerate((None, z)):
            err[test, j] = s.fit(x, y, feature, g, False, ~test, 55402 + i)[0] - y[test]
    return [
        100 * (1 - f(err[:, 1]) / f(err[:, 0]))
        for f in (lambda e: np.mean(e**2), np.var)
    ]


def run(folder, download=False):
    if sha256((sources.HERE / "SPECIFICITY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed specificity plan")
    paths = s.old.fetch(folder / "paired", download)
    with paths["sig"].open() as f:
        names = f.readline().strip().split("\t")[1:]
    fractions = {"spain": [], "germany": []}
    a = {"spain": s.prepare(folder, download)["spain"]}
    a["germany"], _ = joins.pcawg(paths, a["spain"], fractions)
    j = names.index("Signature_9")
    clock = [names.index("Signature_" + v) for v in ("1", "5")]
    out = {"plan": PLAN}
    for k, n in fractions.items():
        f = np.asarray(n)
        np.testing.assert_allclose(f.sum(axis=1), 1)
        np.testing.assert_allclose(f[:, j], a[k]["z"])
        x, y, z, g, h = audit.common(a[k])
        b = {}
        for name, v in [("clock", f[:, clock]), ("others", np.delete(f, j, axis=1))]:
            r = s.summarize((np.column_stack([x, v]), y, z, g, h), 0)
            b[name] = r["local"]
        out[k] = b
    for k, other in [("spain", "germany"), ("germany", "spain")]:
        rows = {}
        for i, name in enumerate(names):
            train = dict(a[other], z=np.asarray(fractions[other])[:, i])
            test = dict(a[k], z=np.asarray(fractions[k])[:, i])
            ref = audit.frozen(train, test)
            rows[name] = [*local(audit.common(test)), ref["raw"][0], ref["centered"][0]]
        sbs = rows["Signature_9"]
        out[k]["better"] = np.sum(
            np.array(list(rows.values())) > np.array(sbs) + 1e-8, axis=0
        ).tolist()
        out[k]["all"] = rows
    return out
