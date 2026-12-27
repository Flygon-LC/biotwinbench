"""Make the small standalone replication kit, without source tables."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent


def build(dest):
    files = {
        n: (HERE / n).read_bytes()
        for n in ("demo.html", "ORGANS.md", "HOSPITALS.md", "replicate.py")
    }
    files["LICENSE"] = (HERE.parents[2] / "LICENSE").read_bytes()
    report = (HERE / "README.md").read_text()
    report = report[report.index("We can estimate") : report.index("### Replay")]
    report = (
        report.replace(
            "[Original plan](PLAN.md) and [estimates](results.json)",
            "Original plan and estimates",
        )
        .replace(
            "[Seven new sites](EXTENSION.md) and [estimates](extension.json)",
            "Seven new sites",
        )
        .replace(
            "[previous comparison](../populations/README.md)",
            "previous comparison in the full archive",
        )
        .replace(
            "[post-scoring analysis](stress.py)",
            "post-scoring analysis in the full archive",
        )
        .replace(
            "The four downloaded files stay outside the archive.",
            "The three downloaded workbooks stay outside the archive. The full cancer analysis also uses a fourth file.",
        )
    )
    files["README.md"] = (
        """# TeloBench · Cross-study replication kit

[Open the interactive results](demo.html) directly. No installation is needed for the explorer.

For a separate calculation of the six headline point estimates, install NumPy and openpyxl on Python 3.11 or later. From the extracted folder, use the following commands.

```sh
python replicate.py --download
python replicate.py
```

The first command fetches three checksum-verified public workbooks from PubMed Central. The second runs offline. Use --directory to set the cache location. The script uses an independent table join and least-squares solver and stops on a disagreement. Expected results are in the script. It reads no archived predictions. The full TeloBench incidence archive adds all sensitivity checks, resampling, cancer tests and chart generation.

"""
        + report
    ).encode()
    files["SHA256SUMS"] = "".join(
        f"{sha256(b).hexdigest()}  {k}\n" for k, b in sorted(files.items())
    ).encode()
    with ZipFile(dest, "x") as z:
        for name, data in sorted(files.items()):
            z.writestr(
                ZipInfo("TeloBench-replication/" + name),
                data,
                compress_type=ZIP_DEFLATED,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    build(parser.parse_args().path)
