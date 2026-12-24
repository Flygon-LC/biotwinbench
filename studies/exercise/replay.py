"""Reconstruct points and ranks from public aggregate error moments, offline."""

import hashlib
import json
import sys
from collections import Counter

from round_rules import COUNT, ROOT, average, parse, score

SIGNALS = ("pulse", "systolic", "diastolic")
OPTIONS = ("own", "joint", "trees", "dynamic", "own_trees", "last")


def read(name):
    return json.loads((ROOT / name).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entries(roster, records):
    expected = [(r["id"], k) for r in roster for k in range(1, COUNT + 1)]
    if (
        len(set(expected)) != 180
        or [(r["model"], r["round"]) for r in records] != expected
    ):
        raise ValueError("Invalid run inventory or order")
    sha = digest(ROOT / "prompt.txt")
    result = []
    incomplete = []
    for i, m in enumerate(roster):
        block = records[COUNT * i : COUNT * (i + 1)]
        valid = []
        for r in block:
            if r["prompt"] != sha or (r["status"] == "valid") != ("weights" in r):
                raise ValueError("Invalid receipt")
            if r["status"] == "valid":
                if r["returned"] != m["id"] or r["finish"] != "stop":
                    raise ValueError("Model or finish")
                valid.append(parse(json.dumps(r["weights"])))
        meta = {"id": m["id"], "name": m["name"]}
        if len(valid) == COUNT:
            result.append((meta, valid))
        else:
            incomplete.append(
                {
                    **meta,
                    "completed": len(valid),
                    "failures": dict(
                        Counter(r["status"] for r in block if r["status"] != "valid")
                    ),
                }
            )
    return result, incomplete


def controls():
    weights = {
        k: [[int(i == j) for j in range(6)] for _ in range(6)]
        for i, k in enumerate(OPTIONS)
    }
    weights.update(uniform=[[1] * 4] * 6, stack=read("development.json")["stack"])
    return weights


def summary(cells):
    groups = {
        "overall": cells,
        "first": cells[:12],
        "second": cells[12:],
        "full": cells[:6] + cells[12:18],
        "missing": cells[6:12] + cells[18:],
    }
    for s, signal in enumerate(SIGNALS):
        groups[signal] = [x for i, x in enumerate(cells) if i // 2 % 3 == s]
    return {k: average(v) for k, v in groups.items()}


def model_row(info, weights, cycles):
    calls = [score(w, cycles) for w in weights]
    means = [average(v) for v in zip(*calls)]
    distinct = len(
        {tuple(tuple(v / sum(row) for v in row) for row in w) for w in weights}
    )
    return {
        **info,
        **summary(means),
        "runs": [average(v) for v in calls],
        "distinct": distinct,
    }


def table():
    valid, missing = entries(read("roster.json"), read("sealed.json"))
    test = read("holdout.json")
    cycles = [c["cov"] for c in test]
    control = {k: summary(score(v, cycles)) for k, v in controls().items()}
    stack = control["stack"]
    ranked = [model_row(m, w, cycles) for m, w in valid]
    ranked.sort(key=lambda r: -r["overall"])
    ci = read("intervals.json")
    for i, r in enumerate(ranked):
        r["rank"] = 1 + sum(other["overall"] > r["overall"] for other in ranked)
        r["gap"] = r["overall"] - stack["overall"]
        r["interval"] = ci["models"][r["id"]]
        r["both"] = all(r[k] > stack[k] for k in ("first", "second"))
    leaders = [
        [r["id"] for r in ranked if r["runs"][j] == max(x["runs"][j] for x in ranked)]
        for j in range(COUNT)
    ]
    checks = {}
    for pair, (a, b) in {"ridge": (0, 1), "trees": (4, 2)}.items():
        checks[pair] = []
        for i, cycle in enumerate(cycles):
            for mode in (0, 1):
                group = cycle[3 * mode : 3 * mode + 3]
                gain = 100 * average(
                    [1 - c[b][b] / c[a][a] for row in group for c in row]
                )
                checks[pair].append({"gain": gain, "interval": ci[pair][2 * i + mode]})
    return {
        "date": "24 Dec 2026",
        "development": read("development.json")["source"]["complete"],
        "sizes": [t["source"]["complete"] for t in test],
        "ranked": ranked,
        "incomplete": missing,
        "controls": control,
        "leaders": leaders,
        "checks": checks,
    }


def check():
    for item, h in read("inventory.json").items():
        if digest(ROOT / item) != h:
            raise ValueError("Source changed: " + item)
    if table() != read("board.json"):
        raise ValueError("Leaderboard differs")
    print("Verified the 180 calls, aggregate scores, ranks and frozen file hashes.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        with (ROOT / "board.json").open("x") as f:
            json.dump(table(), f, indent=2, allow_nan=False)
            f.write("\n")
    elif sys.argv[1:] == ["--check"]:
        check()
    elif not sys.argv[1:]:
        b = table()
        for r in b["ranked"]:
            print(
                f"{r['rank']:2}  {r['name']:32}  {r['overall']:7.4f}  {r['gap']:+.4f}"
            )
        print(
            "Statistical blend",
            round(b["controls"]["stack"]["overall"], 4),
            "Unranked",
            len(b["incomplete"]),
        )
    else:
        raise SystemExit("Use replay.py [--check]")
