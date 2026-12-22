# JAX and Diffrax reserve rollouts

This optional baseline runs the fictional ten-reserve model from [discovery_compute.py](discovery_compute.py). It uses the same PCG64 normal inputs, paired control and comparison arms, ten-system ring, explicit Euler time step and per-step projection to the unit interval. It shares the streaming statistics and histogram-based tail summaries. This is a numerical exercise without clinical interpretation.

## Run

Use Python 3.12 from the repository root. For a CPU smoke test in an isolated environment, install the tested versions and run the module.

```sh
python -m pip install 'jax==0.12.2' 'diffrax==0.7.2'
JAX_PLATFORMS=cpu python -m colab.jax_rollout --population 128 --chunk-size 64
python -m unittest discover -s tests -p test_jax_rollout.py -v
```

In Colab with accelerator-enabled JAX, keep the runtime's compatible accelerator installation. Add Diffrax if needed. Inspect the devices before running a large job.

```python
import jax
from colab.discovery_compute import Config
from colab.jax_rollout import run

print(jax.devices())
config = Config(population=1_000_000, chunk_size=4096, rollouts=8, steps=24)
result = run(config, solver="diffrax", checkpoint="/content/drive/MyDrive/reserve-diffrax.json")
print(result)
```

The example assumes Drive has been mounted. Use a separate file for each configuration and a single writer. To test recovery, run with `max_chunks=2`, then repeat without that argument. A checkpoint records completed statistics and the next PCG64 state. A mismatched solver, device, configuration or recorded package version is rejected. This baseline writes aggregate summaries only. Use the [main compute layer](discovery_compute.md) for per-member Parquet or Zarr output.

## Numerical checks

The default `diffrax` mode invokes the Diffrax Euler step inside a compiled JAX loop. The vector field is autonomous, so each call uses the same interval from zero to dt. A second mode, `--solver jax`, computes the same projected step directly and needs only JAX and NumPy. Both modes project every step, including intermediate steps.

The tests compare both solvers against NumPy on identical draws, including states at the clamp boundaries, and check exact neutrality at zero intensity. Paired differences are computed before the organ reduction to avoid spurious negative outcomes from separately rounded float32 means. Very small nonzero differences near zero or a histogram edge can change a count across devices. Exact resume tests use the same backend, hardware and configuration.

A CPU verification run with the pinned libraries, NumPy 2.5.5, the configuration above and seed 42 completed all 1,000,000 synthetic members. Mean paired change was 0.002599272, Monte Carlo standard error was 0.0000004185 and the fraction of rollouts with negative changes was 0.01236425. These values check simulation reproducibility. They do not measure model intelligence or the efficacy of any real intervention.
