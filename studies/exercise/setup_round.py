"""Run inside studies/exercise. Only the 1999 development cycle is read."""

import json
import sys
from pathlib import Path

from physiology import develop, load, prompt

if __name__ == "__main__":
    train, info = load(sys.argv[1], 1999)
    cov, stack = develop(train)
    txt = prompt(cov, len(train[0]))
    dev = (
        json.dumps({"source": info, "stack": stack, "cov": cov.tolist()}, indent=2)
        + "\n"
    )
    for file, contents in [("prompt.txt", txt), ("development.json", dev)]:
        path = Path(file)
        if path.exists():
            if contents != path.read_text():
                raise ValueError(file + " differs from the freeze")
        else:
            path.write_text(contents)
