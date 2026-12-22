# Discovery compute

The simulation uses a fictional, dimensionless reserve for each of ten named organs. It uses synthetic inputs and coefficients chosen for the benchmark. The candidate is a toy forcing term with positive and negative organ effects. The outputs have no clinical interpretation.

## Run offline

From the repository root, use a Python 3.10+ environment with NumPy installed. CPU execution needs NumPy and has no network dependency.

```bash
python -m colab.discovery_compute --backend numpy --population 100000
python -m unittest discover -s tests -p test_discovery_compute.py -v
```

A CUDA-enabled PyTorch installation enables GPU execution. The default `--backend auto --device auto` chooses CUDA PyTorch when available and NumPy otherwise. To require a GPU, use `--backend torch --device cuda`. To compare against PyTorch on the CPU, use `--backend torch --device cpu` and consider setting `OMP_NUM_THREADS=2` before launching Python. A CUDA-compatible CuPy installation also works with `--backend cupy --device cuda`. All backends run the same float32, fixed-step Euler update. Small floating-point differences across backends can affect histogram bin boundaries or the sign of a near-zero rollout delta.

## Resume a run or export member rows

Persist the checkpoint and any output directories on the same mounted filesystem you plan to use after reconnecting. Use one writer per run. Create each new run with a fresh checkpoint path and empty output directories. The two export options are independent and require `pyarrow` or `zarr>=3`, respectively.

```bash
python -m colab.discovery_compute --backend torch --device cuda \
  --population 1000000 --chunk-size 4096 \
  --checkpoint /content/drive/MyDrive/discovery/run-01/state.json \
  --parquet-dir /content/drive/MyDrive/discovery/run-01/parquet \
  --zarr-dir /content/drive/MyDrive/discovery/run-01/zarr
```

Reissue the same command to continue. `--max-chunks N` optionally limits the work per invocation. The checkpoint records the next member, PCG64 state, and aggregate statistics after the exports for that chunk finish. A retry rewrites any uncommitted part. Read only parts whose exclusive ending member ID is at most the checkpoint's `next_member` when inspecting a run that was interrupted. Parquet is a directory of part files. Zarr is a directory of independent per-chunk groups, each with one array per column. Changed run settings, resolved backend, recorded versions, or resolved output paths require a fresh checkpoint.

## Interpret the output

Each member has a synthetic baseline plus independently sampled rollout disturbances. Within each rollout, control and candidate use identical inputs. Neighboring organ reserves interact on a ring, and the update clamps reserves to [0, 1]. Each rollout score is the mean terminal reserve across organs. The paired delta is candidate minus control.

- `delta_mean` averages member deltas after averaging the paired rollouts per member.
- `member_delta_sd` measures between-member variability. `delta_mc_se` is the Monte Carlo standard error of the mean using members as independent units.
- `mean_within_member_rollout_sd` measures the average spread across each member's paired rollout deltas. `worse_rollout_fraction` counts strictly negative paired rollout deltas.
- `delta_p05_approx` and `delta_lower_5pct_mean_approx` estimate the fifth percentile and the mean of the lowest 5% of member deltas. Both use a fixed histogram over [-1, 1] with 0.001-wide bins and bin midpoints.
- `organ_delta_mean` reports each organ's paired mean terminal reserve difference.

Working memory scales with chunk size times rollouts times organ count. The checkpoint stores a fixed-size histogram and running totals. Optional outputs store member summaries and organ deltas, while rollout trajectories are discarded.
