"""Unranked check on public non-ICGC lung tumor measurements."""

import argparse
import json
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from openpyxl import load_workbook
from scipy.special import expit
from scipy.stats import rankdata

from .evaluate import delta, tidy
from .families import labels
from .line_audit import auc
from .second import read
from .sources import load

HERE = Path(__file__).parent
FILES = {
    "table1.xlsx": (
        "https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/729/S-EPMC5571729/Files/NIHMS893058-supplement-Supplementary_Table_1.xlsx",
        "8f0bee540b3ab746d23106698faf88fe7c2e6f651b7c9698eb132c10cdb3010f",
    ),
    "ddr.xlsx": (
        "https://api.gdc.cancer.gov/data/5dd5a767-8f9f-4579-abee-b1306a4d0ad2",
        "aaa533307fc3e684640da0d54ea2688bbfeea545e17b4d5a9067cf4fc5cf6ef5",
    ),
    "mmc18.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC11293586.1/mmc18.xlsx",
        "aaca1a682618c7afb792897dde245802c51d48909d02fa628ee468afbf6f00c5",
    ),
}


def download_checked(url, digest):
    # BioStudies mirrors can drop long responses. Only resume a matching byte range.
    data = bytearray()
    ceiling = 60000000
    for trial in range(6):
        offset = len(data)
        try:
            req = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urlopen(req, timeout=75) as resp:
                if resp.status == 206:
                    if not resp.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise ValueError("wrong range")
                elif resp.status == 200:
                    data.clear()
                else:
                    raise OSError("unexpected response")
                while chunk := resp.read(131072):
                    data.extend(chunk)
                    if len(data) > ceiling:
                        raise ValueError("download too large")
            if sha256(data).hexdigest() == digest:
                return data
            if not resp.headers.get("Accept-Ranges") or len(data) <= offset:
                data.clear()
        except OSError:
            if trial == 5:
                raise
        time.sleep(1)
    raise ValueError("changed or incomplete source table")


def fetch(folder, download):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        file = folder / name
        if download and not file.exists():
            data = download_checked(url, digest)
            with file.open("xb") as f:
                file.chmod(0o600)
                f.write(data)
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("file changed: " + name)


def external(folder, download):
    fetch(folder, download)

    def sheet(name, index, skip):
        with closing(load_workbook(folder / name, read_only=True, data_only=True)) as w:
            return list(w.worksheets[index].values)[skip:]

    def matching(rows, key):
        out = {}
        for r in rows:
            if r[key] in ids:
                if r[key] in out:
                    raise ValueError("duplicate sample")
                out[r[key]] = r
        return out

    m = [v for v in sheet("mmc18.xlsx", 0, 3) if v[7] == "TCGA-LUAD"]
    ids = {v[6][:15] for v in m}
    if len(ids) != 97 or len(m) != 97 or len({v[10] for v in m}) != 97:
        raise ValueError("lung roster")
    tl = matching(sheet("table1.xlsx", 1, 1), 0)
    dd = matching(sheet("ddr.xlsx", 7, 4), 1)
    feats = []
    outcomes = []
    exome = []
    for r in m:
        key = r[6][:15]
        if key not in tl or key not in dd:
            continue
        p, q = tl[key], dd[key]
        if not (
            p[1] == q[2] == "LUAD"
            and p[4] == r[10] == q[0]
            and p[12] in ["male", "female"]
            and np.isclose(p[8], np.log(p[7] / p[6]))
            and r[2] == r[3] + r[4]
        ):
            raise ValueError("sample mismatch")
        feats.append(
            [
                p[11] if isinstance(p[11], (float, int)) else np.nan,
                p[12] == "female",
                q[34],
                q[35],
                q[36] > 0,
                q[5],
                q[27],
                p[7],
                p[6],
                p[8],
            ]
        )
        outcomes.append([r[3] > 0, r[4] > 0])
        exome.append(p[3] == "WXS")
    if len(feats) != 95 or sum(exome) != 80:
        raise ValueError("external overlap differs")
    return np.asarray(feats, float), np.asarray(outcomes, bool), np.asarray(exome)


def transform(v):
    a = np.asarray(v, float).copy()
    for k in [0, 2, 3, 5, 6, 7, 8, 9]:
        j = np.isfinite(a[:, k])
        a[j, k] = rankdata(a[j, k]) - (j.sum() + 1) / 2
        a[~j, k] = 0
        sd = a[:, k].std()
        if sd > 0:
            a[:, k] /= sd
    return np.column_stack([np.ones(len(a)), a[:, :7], a[:, 6] ** 2, a[:, 7:]])


def source(folder, download):
    d = load(folder, download, junctions=True, annotations=read(folder, download))
    keep = (~np.char.endswith(d["g"], "-US")) & ~np.isin(
        labels(d), ["lung", "bone", "soft tissue"]
    )
    g = d["g"][keep]
    v = np.column_stack(
        (d["core"][:, [0, 2, 3, 4, 5, 6, 7]], d["dna"], d["dna"][:, 0] - d["dna"][:, 1])
    )[keep]
    x = np.empty((len(g), 12))
    for i in np.unique(g):
        x[g == i] = transform(v[g == i])
    return x, d["annotations"][keep, 1:3] > 0, g


def fit(x, y, w):
    reg = np.full(len(x.T), 0.05)
    reg[0] = 0
    b = np.zeros(len(reg))
    for _ in range(50):
        p = expit(x @ b)
        grad = x.T @ (w * (p - y)) + reg * b
        if np.max(np.abs(grad)) < 1e-9:
            return b
        b -= np.linalg.solve((x.T * (w * p * (1 - p))) @ x + np.diag(reg), grad)
    raise ValueError("nonconvergence")


def train(x, y, w, ratio=False):
    coefs = np.zeros((2, 2, x.shape[1]))
    for k in range(2):
        for j, ix in enumerate(
            [np.arange(9), np.r_[0:9, 11] if ratio else np.arange(11)]
        ):
            coefs[k, j, ix] = fit(x[:, ix], y[:, k], w)
    return coefs


def predict(x, coefs):
    return expit(x @ coefs.reshape(4, -1).T).reshape(-1, 2, 2)


def score(y, p):
    if np.any(y.sum(0) == 0) or np.any(y.sum(0) == len(y)):
        return None
    e = ((p - y[:, :, None]) ** 2).mean(0)
    a = np.array(
        [auc(y[:, k], p[:, k, 1]) - auc(y[:, k], p[:, k, 0]) for k in range(2)]
    )
    return np.r_[delta(e[:, 1], e[:, 0]), a, a[0] - a[1]]


def run(folder, download):
    a, y, g = source(folder, download)
    b, t, ix = external(folder, download)
    groups, index, counts = np.unique(g, return_inverse=True, return_counts=True)
    w = 1 / (len(groups) * counts[index])
    beta = train(a, y, w)
    ratio = train(a, y, w, True)
    rng = np.random.default_rng(1304)
    z = transform(b[ix])
    obs = t[ix]
    p = predict(z, beta)

    def summarize(y, p):
        return {
            "n": len(y),
            "events": y.sum(0).tolist(),
            "brier": ((p - y[:, :, None]) ** 2).mean(0).tolist(),
            "auc": [[auc(y[:, k], p[:, k, j]) for j in range(2)] for k in range(2)],
            "gains": score(y, p).tolist(),
        }

    out = {
        "plan": sha256((HERE / "LUNG.md").read_bytes()).hexdigest(),
        "training": [len(g), len(groups)],
        "primary": summarize(obs, p),
        "ratio": summarize(obs, predict(z, ratio)),
        "all": summarize(t, predict(transform(b), beta)),
    }
    sh = 0
    blocks = np.array_split(np.argsort(p[:, 0, 0]), 4)
    for _ in range(999):
        other = z.copy()
        for ids in blocks:
            other[ids, 9:] = z[rng.permutation(ids), 9:]
        sh += (
            np.mean((predict(other, beta)[:, 0, 1] - obs[:, 0]) ** 2)
            > out["primary"]["brier"][0][1]
        )
    out["beaten"] = int(sh)
    for name, n in [("fixed", 5000), ("refitted", 1000)]:
        values = []
        for _ in range(n):
            q = p
            if name == "refitted":
                k = len(groups)
                draws = rng.multinomial(k, np.ones(k) / k)
                q = predict(z, train(a, y, w * draws[index]))
            ids = rng.integers(len(obs), size=len(obs))
            r = score(obs[ids], q[ids])
            if r is not None:
                values.append(r)
        out[name] = {
            "samples": len(values),
            "interval": np.percentile(values, [2.5, 97.5], axis=0).T.tolist(),
        }
    return tidy(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    path = HERE / "lung.json"
    txt = json.dumps(run(args.folder, args.download), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("external tumor check differs")
        print("Matched external lung comparison.")
    else:
        path.write_text(txt)
