"""Streaming Monte Carlo for a fictional ten-organ reserve model."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


ORGANS = (
    "cardiac", "pulmonary", "hepatic", "renal", "neural",
    "immune", "gut", "muscle", "bone", "skin",
)
# Dimensionless coefficients chosen to create competing outcomes in a toy model.
TRADEOFF = (0.14, 0.09, 0.07, -0.12, 0.04, -0.08, -0.09, 0.06, -0.05, -0.03)
BINS = 2000
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class Config:
    population: int = 100_000
    chunk_size: int = 4096
    rollouts: int = 8
    steps: int = 24
    dt: float = 0.1
    intensity: float = 0.7
    seed: int = 42

    def __post_init__(self):
        for name in ("population", "chunk_size", "rollouts", "steps", "seed"):
            value = getattr(self, name)
            minimum = 0 if name == "seed" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not 0 < self.dt <= 0.25:
            raise ValueError("dt must be in (0, 0.25]")
        if not 0 <= self.intensity <= 1:
            raise ValueError("intensity must be in [0, 1]")


class Backend:
    def __init__(self, name="auto", device="auto"):
        if name not in ("auto", "numpy", "torch", "cupy"):
            raise ValueError(f"unknown backend: {name}")
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"unknown device: {device}")

        if name in ("auto", "torch") and (device != "cpu" or name == "torch"):
            try:
                import torch
            except (ImportError, OSError):
                if name == "torch":
                    raise
            else:
                if name == "torch" or torch.cuda.is_available():
                    self.device = (
                        "cuda" if device == "auto" and torch.cuda.is_available()
                        else "cpu" if device == "auto" else device
                    )
                    if self.device == "cuda" and not torch.cuda.is_available():
                        raise RuntimeError("PyTorch could not find a CUDA device")
                    self.name, self.xp = "torch", torch
                    self.signature = {
                        "name": self.name, "device": self.device,
                        "version": str(torch.__version__),
                    }
                    if self.device == "cuda":
                        self.signature.update(
                            hardware=torch.cuda.get_device_name(),
                            capability=list(torch.cuda.get_device_capability()),
                        )
                    return

        if name == "cupy":
            if device == "cpu":
                raise ValueError("CuPy requires CUDA")
            import cupy

            device_id = cupy.cuda.runtime.getDevice()
            properties = cupy.cuda.runtime.getDeviceProperties(device_id)
            hardware = properties["name"]
            if isinstance(hardware, bytes):
                hardware = hardware.decode()
            self.name, self.device, self.xp = "cupy", "cuda", cupy
            self.signature = {
                "name": self.name, "device": self.device, "version": cupy.__version__,
                "hardware": hardware,
                "capability": [properties["major"], properties["minor"]],
            }
            return

        if device == "cuda":
            raise RuntimeError("CUDA requires a CUDA-enabled PyTorch or CuPy backend")
        self.name, self.device, self.xp = "numpy", "cpu", np
        self.signature = {"name": self.name, "device": self.device, "version": np.__version__}

    def array(self, value):
        if self.name == "torch":
            return self.xp.as_tensor(value, dtype=self.xp.float32, device=self.device)
        return self.xp.asarray(value, dtype=self.xp.float32)

    def host(self, value):
        if self.name == "torch":
            return value.cpu().numpy()
        if self.name == "cupy":
            return self.xp.asnumpy(value)
        return value


def simulate_chunk(noise, config, backend):
    """Return member summaries from (members, rollouts + 1, 10) normal inputs."""
    xp = backend.xp
    samples = backend.array(noise)
    trait = samples[:, :1, :]
    shocks = samples[:, 1:, :]
    baseline = xp.clip(0.66 + 0.11 * trait, 0.28, 0.94)
    initial = xp.clip(baseline + 0.045 * shocks, 0.0, 1.0)
    forcing = 0.035 * shocks
    tradeoff = backend.array(TRADEOFF) * config.intensity

    def integrate(effect):
        reserve = initial
        for _ in range(config.steps):
            neighbors = (xp.roll(reserve, 1, -1) + xp.roll(reserve, -1, -1)) * 0.5
            drift = (
                0.42 * (baseline - reserve)
                + 0.22 * (neighbors - reserve)
                + forcing + effect
                - 0.1 * effect * effect
            )
            reserve = xp.clip(reserve + config.dt * drift, 0.0, 1.0)
        return reserve

    control = integrate(0.0)
    candidate = integrate(tradeoff)
    control_score = control.mean(-1)
    candidate_score = candidate.mean(-1)
    delta = candidate_score - control_score
    member_delta = delta.mean(-1)
    centered = delta - member_delta[:, None]
    return {
        "control": backend.host(control_score.mean(-1)),
        "candidate": backend.host(candidate_score.mean(-1)),
        "delta": backend.host(member_delta),
        "rollout_sd": backend.host((centered * centered).mean(-1) ** 0.5),
        "worse_rollouts": backend.host((delta < 0).sum(-1)),
        "organ_delta": backend.host((candidate - control).mean(1)),
    }


def _empty_stats():
    return {
        "control": 0.0, "candidate": 0.0, "delta": 0.0, "delta_squared": 0.0,
        "rollout_sd": 0.0, "worse_rollouts": 0,
        "organ_delta": [0.0] * len(ORGANS), "histogram": [0] * BINS,
    }


def _accumulate(stats, rows):
    for name in ("control", "candidate", "delta", "rollout_sd"):
        stats[name] += float(rows[name].sum(dtype=np.float64))
    delta = rows["delta"].astype(np.float64)
    stats["delta_squared"] += float(np.dot(delta, delta))
    stats["worse_rollouts"] += int(rows["worse_rollouts"].sum(dtype=np.int64))
    stats["organ_delta"] = (
        np.asarray(stats["organ_delta"]) + rows["organ_delta"].sum(axis=0, dtype=np.float64)
    ).tolist()
    counts, _ = np.histogram(delta, bins=BINS, range=(-1, 1))
    stats["histogram"] = (np.asarray(stats["histogram"]) + counts).tolist()


def _report(state, config):
    members = state["next_member"]
    result = {"members": members, "complete": members == config.population}
    if not members:
        return result

    stats = state["stats"]
    mean = stats["delta"] / members
    variance = max(0.0, stats["delta_squared"] / members - mean * mean)
    histogram = np.asarray(stats["histogram"])
    tail_count = math.ceil(members * 0.05)
    cumulative = histogram.cumsum()
    cutoff = int(cumulative.searchsorted(tail_count))
    tail_weights = histogram[:cutoff + 1].copy()
    tail_weights[-1] -= cumulative[cutoff] - tail_count
    width = 2 / BINS
    midpoints = -1 + width * (np.arange(cutoff + 1) + 0.5)
    organ_means = {
        name: total / members
        for name, total in zip(ORGANS, stats["organ_delta"], strict=True)
    }
    result.update(
        control_mean=stats["control"] / members,
        candidate_mean=stats["candidate"] / members,
        delta_mean=mean,
        member_delta_sd=math.sqrt(variance),
        delta_mc_se=math.sqrt(variance / (members - 1)) if members > 1 else None,
        mean_within_member_rollout_sd=stats["rollout_sd"] / members,
        worse_rollout_fraction=stats["worse_rollouts"] / (members * config.rollouts),
        delta_p05_approx=float(midpoints[-1]),
        delta_lower_5pct_mean_approx=float(np.dot(tail_weights, midpoints) / tail_count),
        organ_delta_mean=organ_means,
    )
    return result


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class MemberOutput:
    def __init__(self, parquet_dir, zarr_dir):
        self.parquet_dir = parquet_dir
        self.zarr_dir = zarr_dir
        if parquet_dir is not None:
            import pyarrow as pa
            import pyarrow.parquet as pq

            self.pa, self.pq = pa, pq
            parquet_dir.mkdir(parents=True, exist_ok=True)
        if zarr_dir is not None:
            import zarr

            self.zarr = zarr
            zarr_dir.mkdir(parents=True, exist_ok=True)

    def write(self, start, stop, rows):
        if self.parquet_dir is None and self.zarr_dir is None:
            return
        columns = {
            name: values for name, values in rows.items() if name != "organ_delta"
        }
        columns["member_id"] = np.arange(start, stop, dtype=np.int64)
        for i, name in enumerate(ORGANS):
            columns[f"delta_{name}"] = rows["organ_delta"][:, i].copy()
        stem = f"members-{start:012d}-{stop:012d}"
        if self.parquet_dir is not None:
            path = self.parquet_dir / f"{stem}.parquet"
            temporary = path.with_suffix(".tmp")
            self.pq.write_table(self.pa.table(columns), temporary)
            os.replace(temporary, path)
        if self.zarr_dir is not None:
            group = self.zarr.open_group(
                str(self.zarr_dir / f"{stem}.zarr"), mode="w", zarr_format=2
            )
            for name, values in columns.items():
                group.create_array(name, data=values)


def run(
    config=Config(), *, backend="auto", device="auto", checkpoint=None,
    parquet_dir=None, zarr_dir=None, max_chunks=None,
):
    """Run or resume a single-writer simulation, committing each finished chunk."""
    if max_chunks is not None and (type(max_chunks) is not int or max_chunks < 0):
        raise ValueError("max_chunks must be a nonnegative integer")
    compute = Backend(backend, device)
    checkpoint, parquet_dir, zarr_dir = (
        Path(path).expanduser().resolve() if path is not None else None
        for path in (checkpoint, parquet_dir, zarr_dir)
    )
    output_dirs = [path for path in (parquet_dir, zarr_dir) if path is not None]
    if output_dirs and checkpoint is None:
        raise ValueError("member outputs require a checkpoint")
    for directory in output_dirs:
        if directory.is_relative_to(checkpoint) or checkpoint.is_relative_to(directory):
            raise ValueError("checkpoint must be a file separate from output directories")
    if parquet_dir is not None and zarr_dir is not None and (
        parquet_dir.is_relative_to(zarr_dir) or zarr_dir.is_relative_to(parquet_dir)
    ):
        raise ValueError("Parquet and Zarr output directories must be separate")

    run_key = {
        "version": CHECKPOINT_VERSION,
        "config": asdict(config),
        "backend": compute.signature,
        "numpy": np.__version__,
        "parquet_dir": str(parquet_dir) if parquet_dir is not None else None,
        "zarr_dir": str(zarr_dir) if zarr_dir is not None else None,
    }
    rng = np.random.Generator(np.random.PCG64(config.seed))
    if checkpoint is not None and checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["run_key"] != run_key:
            raise ValueError("checkpoint does not match the requested configuration, backend or paths")
        rng.bit_generator.state = state["rng"]
    else:
        for directory in output_dirs:
            if directory.exists() and any(directory.iterdir()):
                raise ValueError(f"output directory must start empty: {directory}")
        state = {"run_key": run_key, "next_member": 0, "rng": rng.bit_generator.state,
                 "stats": _empty_stats()}

    output = MemberOutput(parquet_dir, zarr_dir)
    if checkpoint is not None and not checkpoint.exists():
        _write_json(checkpoint, state)
    for index, start in enumerate(range(state["next_member"], config.population, config.chunk_size)):
        if max_chunks is not None and index >= max_chunks:
            break
        stop = min(start + config.chunk_size, config.population)
        noise = rng.standard_normal(
            (stop - start, config.rollouts + 1, len(ORGANS)), dtype=np.float32
        )
        rows = simulate_chunk(noise, config, compute)
        output.write(start, stop, rows)
        _accumulate(state["stats"], rows)
        state["next_member"] = stop
        state["rng"] = rng.bit_generator.state
        if checkpoint is not None:
            _write_json(checkpoint, state)
    return {"backend": compute.signature, **_report(state, config)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = Config()
    for name, default in asdict(defaults).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    parser.add_argument("--backend", choices=("auto", "numpy", "torch", "cupy"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--parquet-dir", type=Path)
    parser.add_argument("--zarr-dir", type=Path)
    parser.add_argument("--max-chunks", type=int)
    args = vars(parser.parse_args())
    config = Config(**{name: args.pop(name) for name in asdict(defaults)})
    print(json.dumps(run(config, **args), indent=2))


if __name__ == "__main__":
    main()
