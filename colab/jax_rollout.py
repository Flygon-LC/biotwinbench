"""Optional JAX/Diffrax fixed-step baseline for the ten-reserve toy model."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

if __package__:
    from . import discovery_compute as base
else:
    import discovery_compute as base


def _drift(t, reserve, args):
    del t  # autonomous dynamics
    baseline, forcing, effect = args
    neighbors = (jnp.roll(reserve, 1, -1) + jnp.roll(reserve, -1, -1)) * .5
    return (.42 * (baseline - reserve) + .22 * (neighbors - reserve)
            + forcing + effect - .1 * effect * effect)


@partial(jax.jit, static_argnames=("steps", "solver"))
def _kernel(samples, dt, intensity, *, steps, solver):
    baseline = jnp.clip(.66 + .11 * samples[:, :1], .28, .94)
    shocks = samples[:, 1:]
    initial = jnp.clip(baseline + .045 * shocks, 0., 1.)
    tradeoff = jnp.asarray(base.TRADEOFF, dtype=jnp.float32) * intensity
    effects = jnp.stack((jnp.zeros_like(tradeoff), tradeoff))[:, None, None, :]
    args = (baseline, .035 * shocks, effects)
    # The leading dimension pairs each control with the same shocks and traits.
    pair = jnp.stack((initial, initial))
    if solver == "diffrax":
        import diffrax

        term = diffrax.ODETerm(_drift)
        euler = diffrax.Euler()
        state = euler.init(term, 0., dt, pair, args)

        def advance(y):
            # Fixed Euler has no hidden solver state. Reset time for each autonomous
            # step to avoid float32 cancellation when differencing large times.
            return euler.step(term, 0., dt, y, args, state, made_jump=False)[0]
    else:
        def advance(y):
            return y + dt * _drift(0., y, args)

    def project(_, y):
        return jnp.clip(advance(y), 0., 1.)

    control, candidate = jax.lax.fori_loop(0, steps, project, pair)
    before = control.mean(-1)
    after = candidate.mean(-1)
    # Difference before reduction keeps identical arms exactly neutral, avoiding
    # spurious negative counts from separately rounded float32 reductions.
    paired_delta = candidate - control
    delta = paired_delta.mean(-1)
    return {
        "control": before.mean(-1), "candidate": after.mean(-1),
        "delta": delta.mean(-1), "rollout_sd": delta.std(-1),
        "worse_rollouts": (delta < 0).sum(-1),
        "organ_delta": paired_delta.mean(1),
    }


def simulate_chunk(noise, config, *, solver="diffrax"):
    """Compute the same member-level outputs and shapes as discovery_compute."""
    if solver not in ("jax", "diffrax"):
        raise ValueError("solver must be jax or diffrax")
    noise = np.asarray(noise, dtype=np.float32)
    if (noise.ndim != 3 or not len(noise)
            or noise.shape[1:] != (config.rollouts + 1, len(base.ORGANS))
            or not np.isfinite(noise).all()):
        raise ValueError("expected finite noise shaped (members, rollouts + 1, 10)")
    result = _kernel(noise, np.float32(config.dt), np.float32(config.intensity),
                     steps=config.steps, solver=solver)
    return {key: np.asarray(v) for key, v in jax.device_get(result).items()}


def run(config=base.Config(), *, solver="diffrax", checkpoint=None, max_chunks=None):
    """Stream the PCG64 population in chunks, saving completed work atomically."""
    if solver not in ("jax", "diffrax"):
        raise ValueError("solver must be jax or diffrax")
    if max_chunks is not None and (type(max_chunks) is not int or max_chunks < 0):
        raise ValueError("max_chunks must be a nonnegative integer")
    device = jax.devices()[0]
    backend = {"name": solver, "jax": jax.__version__, "device": device.platform,
               "hardware": device.device_kind}
    if solver == "diffrax":
        import diffrax
        backend["diffrax"] = diffrax.__version__
    run_key = {"version": 1, "config": asdict(config), "backend": backend,
               "numpy": np.__version__, "summary_version": base.CHECKPOINT_VERSION}
    rng = np.random.Generator(np.random.PCG64(config.seed))
    path = Path(checkpoint).expanduser() if checkpoint is not None else None
    if path is not None and path.exists():
        state = json.loads(path.read_text())
        if state["run_key"] != run_key:
            raise ValueError("checkpoint does not match requested configuration or backend")
        rng.bit_generator.state = state["rng"]
    else:
        state = {"run_key": run_key, "next_member": 0, "stats": base._empty_stats(),
                 "rng": rng.bit_generator.state}

    starts = range(state["next_member"], config.population, config.chunk_size)
    for i, start in enumerate(starts):
        if max_chunks is not None and i >= max_chunks:
            break
        stop = min(start + config.chunk_size, config.population)
        inputs = rng.standard_normal(
            (stop - start, config.rollouts + 1, len(base.ORGANS)), dtype=np.float32
        )
        rows = simulate_chunk(inputs, config, solver=solver)
        base._accumulate(state["stats"], rows)
        state.update(next_member=stop, rng=rng.bit_generator.state)
        if path is not None:
            base._write_json(path, state)
    return {"backend": backend, **base._report(state, config)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = asdict(base.Config())
    for key, value in defaults.items():
        parser.add_argument("--" + key.replace("_", "-"), default=value, type=type(value))
    parser.add_argument("--solver", choices=("jax", "diffrax"), default="diffrax")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-chunks", type=int)
    args = vars(parser.parse_args())
    config = base.Config(**{key: args.pop(key) for key in defaults})
    print(json.dumps(run(config, **args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
