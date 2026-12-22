"""Measure paired spatial samples in the Sturm & Picard fibroblast time series.

Source: https://doi.org/10.6084/m9.figshare.18444731.v1 (CC BY 4.0).
Requires NumPy and Pillow. Use --cache outside the repository for range downloads
or --archive for a complete, local copy. No later images are fetched by "early".
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tempfile
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://ndownloader.figshare.com/files/33212189"
SIZE = 2_967_813_048
MD5 = "d17aba5551d64311b889a086ebee198e"
DIRECTORY_START = 2_966_852_537
DIRECTORY_SHA256 = "3241475bd8739ebe5fe982bf36406b649bd7b8aff7e02bcd4fd1a2619063ba40"
LINES = dict(zip((6, 7, 8, 12, 13, 14), "ABCDEF"))  # A-C SURF1, D-F reference
PASSAGES = {"early": range(14, 23), "late": range(23, 33)}
# This P24 predates P21-23. The second P24 on December 2 follows P23.
OUT_OF_ORDER = (
    "Cellular_Lifespan_Study_Brightfield_Images/PhaseII/2018-11-10/"
    "hFB12, CTRL, P24, 1-5Mcells, 5-days growth, 10x.jpg"
)
CONTROL = re.compile(
    r"Cellular_Lifespan_Study_Brightfield_Images/PhaseII/(\d{4}-\d{2}-\d{2})/"
    r"hFB(\d+),\s*CTRL,\s*P(\d+),.*?\b10x\b.*?\.jpe?g",
    re.IGNORECASE,
)


def get_range(start: int, stop: int) -> bytes:
    """Retrieve exactly [start, stop). Never accept a full-archive fallback."""
    span = f"{start}-{stop - 1}"
    request = urllib.request.Request(URL, headers={"Range": f"bytes={span}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{SIZE}"
                ):
                    raise ValueError(f"Unexpected Figshare range response for {span}")
                data = response.read(stop - start + 1)
                if len(data) != stop - start:
                    raise OSError(f"Short or oversized range {span}")
                return data
        except (OSError, IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def select(entries, phase):
    """ISO date is the first variable component of matching paths."""
    choices = {}
    for entry in sorted(entries, key=lambda item: item.filename):
        match = CONTROL.fullmatch(entry.filename)
        if match and entry.filename != OUT_OF_ORDER:
            _, source, passage = match.groups()
            line = LINES.get(int(source))
            if line and 14 <= int(passage) <= 32:
                choices.setdefault((line, int(passage)), entry)
    previous = {}
    selected = {}
    for (line, passage), entry in sorted(choices.items()):
        date = CONTROL.fullmatch(entry.filename).group(1)
        if date <= previous.get(line, ""):
            raise ValueError(f"Non-increasing dates at {line} P{passage}")
        previous[line] = date
        if passage in PASSAGES[phase]:
            selected[line, passage] = entry
    return selected


def images(phase: str, archive: Path | None, cache: Path | None):
    """Use a sparse temporary ZIP to let zipfile validate headers and CRCs."""
    with tempfile.TemporaryFile() if archive is None else archive.open("rb") as fp:
        if archive is None:
            cache.mkdir(parents=True, exist_ok=True)
            index = cache / "central-directory.bin"
            directory = (
                index.read_bytes()
                if index.exists()
                else get_range(DIRECTORY_START, SIZE)
            )
            if hashlib.sha256(directory).hexdigest() != DIRECTORY_SHA256:
                raise ValueError("Figshare ZIP directory checksum mismatch")
            index.write_bytes(directory)
            fp.seek(DIRECTORY_START)
            fp.write(directory)
        else:
            if (
                archive.stat().st_size != SIZE
                or hashlib.file_digest(fp, "md5").hexdigest() != MD5
            ):
                raise ValueError("Unexpected ZIP size or MD5")
            fp.seek(0)

        with zipfile.ZipFile(fp) as zf:
            chosen = select(zf.infolist(), phase)
            if archive is None:
                # Stop each range before the next member, even when stages are interleaved.
                offsets = sorted(item.header_offset for item in zf.infolist())
                stops = dict(zip(offsets, offsets[1:] + [DIRECTORY_START]))

                def fetch(entry):
                    start = entry.header_offset
                    path = cache / f"{start}.zip_part"
                    part = (
                        path.read_bytes()
                        if path.exists()
                        else get_range(start, stops[start])
                    )
                    if len(part) != stops[start] - start:
                        raise ValueError(f"Incorrect cached range length at {start}")
                    if not path.exists():
                        path.write_bytes(part)
                    return start, part

                with ThreadPoolExecutor(max_workers=4) as pool:
                    for start, part in pool.map(fetch, chosen.values()):
                        fp.seek(start)
                        fp.write(part)
            for (line, passage), entry in chosen.items():
                data = zf.read(entry)
                if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
                    raise ValueError(f"Bad image size or CRC for {entry.filename}")
                yield line, passage, entry.filename, data


def alignment(tile):
    """Mean (lambda_max - lambda_min) / trace over disjoint 32x32 patches.

    Gradients use central pixel differences, one-sided on tile boundaries.
    The patch tensor is the sum of gradient outer products. Flat patches
    contribute zero. Discard incomplete margins symmetrically.
    """
    h, w = tile.shape
    rows, cols = h // 32, w // 32
    y, x = (h % 32) // 2, (w % 32) // 2
    dy, dx = np.gradient(tile)

    def patch_sum(values):
        center = values[y : y + 32 * rows, x : x + 32 * cols]
        return center.reshape(rows, 32, cols, 32).sum(axis=(1, 3))

    xx, yy, xy = patch_sum(dx * dx), patch_sum(dy * dy), patch_sum(dx * dy)
    gap = np.hypot(xx - yy, 2 * xy)
    trace = xx + yy
    return np.divide(gap, trace, out=np.zeros_like(gap), where=trace > 0).mean()


def difference(tile, lag):
    """Mean over all horizontal and vertical pixel pairs at this lag."""
    across = np.abs(tile[:, lag:] - tile[:, :-lag])
    down = np.abs(tile[lag:] - tile[:-lag])
    return (across.sum() + down.sum()) / (across.size + down.size)


def measure(data, seed, line, passage):
    with Image.open(io.BytesIO(data)) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float64)
    height, width = gray.shape
    # Largest centered grid with equal integer tiles inside the inner 80%.
    h, w = (4 * height // 5) // 4, (4 * width // 5) // 6
    if min(h, w) < 32:
        raise ValueError("Image too small for 32x32 patches")
    y, x = (height - 4 * h) // 2, (width - 6 * w) // 2
    grid = gray[y : y + 4 * h, x : x + 6 * w].reshape(4, h, 6, w)
    tiles = grid.transpose(0, 2, 1, 3).reshape(24, h, w)

    def rank(index):
        return hashlib.sha256(f"{seed}|{line}|{passage}|{index}".encode()).digest()

    features = []
    for index in sorted(range(24), key=rank):  # zero-based, row-major indices
        tile = tiles[index]
        with np.errstate(divide="raise", invalid="raise"):
            features.append(
                (
                    tile.std() / tile.mean(),
                    difference(tile, 16) / difference(tile, 2),
                    alignment(tile),
                )
            )

    def summarize(group):
        values = np.mean(group, axis=0).round(8)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"Invalid feature at {line} P{passage}")
        return dict(zip(("contrast", "scale", "alignment"), values.tolist()))

    return {"primary": summarize(features[:12]), "repeat": summarize(features[12:])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PASSAGES)
    parser.add_argument("--late-seed", help="Required only for late measurements")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Complete local Figshare ZIP")
    source.add_argument(
        "--cache", type=Path, help="Cache directory for individual ZIP ranges"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.phase == "late") != bool(args.late_seed):
        parser.error("Provide --late-seed only and always for the late phase")
    seed = args.late_seed if args.phase == "late" else "early-v1"
    output = {line: {} for line in LINES.values()}
    for line, passage, name, data in images(args.phase, args.archive, args.cache):
        output[line][str(passage)] = {
            **measure(data, seed, line, passage),
            "sha256": hashlib.sha256(data).hexdigest(),
            "name": name,
        }
    args.output.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
