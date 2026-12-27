"""Reproduce the donation comparison with just the original workbook."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .perturb import FILES, HERE, PLAN, clean, donation, donors, verify


def check(folder, download):
    expected = json.loads((HERE / "perturb.json").read_text())
    if (
        expected["plan"] != PLAN
        or sha256((HERE / "PERTURB.md").read_bytes()).hexdigest() != PLAN
    ):
        raise ValueError("Plan changed")
    verified = verify(folder, download, {"donation.xlsx": FILES["donation.xlsx"]})
    if clean(donation(donors(verified))) != expected["donation"]:
        raise ValueError("Donation results changed")
    print("Donation comparison reproduced.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true", required=True)
    args = p.parse_args()
    check(args.directory, args.download)
