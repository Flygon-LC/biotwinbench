"""Replay all five studies in one pass. Only --fetch permits source downloads."""

import argparse
import json
from hashlib import sha256

from . import joint, replay, sources, stress, third, transfer, view
from .replay import HERE, normalize


def verify(folder, fetch=False):
    for name, digest in [
        ("PLAN", replay.PLAN),
        ("STRESS", stress.DESIGN),
        ("THIRD", third.PLAN),
        ("JOINT", joint.PLAN),
        ("TRANSFER", transfer.SPEC),
    ]:
        if sha256((HERE / f"{name}.md").read_bytes()).hexdigest() != digest:
            raise ValueError("Analysis choices changed")
    root = sources.verify(folder, fetch, sources.FILES | sources.EXTRA | sources.PRAGUE)
    for name, method in [
        ("results", replay.build),
        ("stress", stress.build),
        (
            "transfer",
            lambda base: {
                "plan": transfer.SPEC,
                **transfer.transfer(sources.sweden(base)),
            },
        ),
        ("third", lambda base: third.evaluate(sources.prague(base))),
        ("joint", joint.build),
    ]:
        result = normalize(method(root))
        if json.loads((HERE / f"{name}.json").read_text()) != result:
            raise ValueError(f"{name} replay mismatch")
        print(f"{name} reproduced", flush=True)
    view.check()
    print("All five public studies and the offline comparison verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    verify(args.folder, args.fetch)
