"""Publish only scores and enough cross-products for an in-browser blend check."""

import json
import sys
from pathlib import Path

from replay import check, read


def export():
    check()
    d = read("board.json")
    sealed = read("sealed.json")
    # Preserve the difference between sending "none" and omitting the hint.
    efforts = {m["id"]: m["reasoning_effort"] for m in read("roster.json")}
    for r in d["ranked"] + d["incomplete"]:
        r["requested_effort"] = efforts[r["id"]]
    for r in d["ranked"]:
        # Numeric options for the practice controls. No free text or account data.
        r["weights"] = [x["weights"] for x in sealed if x["model"] == r["id"]]
        r["tokens"] = [
            x["usage"]["completion_tokens"] for x in sealed if x["model"] == r["id"]
        ]
        r["within"] = len(r["tokens"]) == 5 and all(1 <= n <= 2048 for n in r["tokens"])
    # Four selectable methods. The two additional diagnostic controls stay in the study.
    d["moments"] = [
        [[[row[:4] for row in m[:4]] for m in task] for task in c["cov"]]
        for c in read("holdout.json")
    ]
    return json.dumps(d, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(export())
