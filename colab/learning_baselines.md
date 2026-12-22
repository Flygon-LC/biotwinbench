# Optional learning accelerators (auxiliary diagnostics)

**These are not official BioTwinBench results.** They are tiny, optional PyTorch
smoke tools for *fictional mathematical systems* that sit beside BioTwinBench
Discovery work. They do not score suites, do not touch gold labels, are not
clinical advice, and are not a real or remote wet-lab protocol.

The BioTwinBench core remains zero-dependency Python. PyTorch is optional. This
folder does not install `torch-geometric`, `torchdiffeq`, vision libraries, or
any other heavyweight package.

## What is fitted

All generators are synthetic:

| Task | Fictional system | Model | Simple baselines |
|---|---|---|---|
| Graph one-step forecast | Ring-lattice tanh oscillator | Dense message-passing net (known adjacency) | persist, train-mean, ridge AR |
| Trajectory forecast | Twisted cubic flow | Neural ODE (learned `f_θ`, Euler unroll) | persist `x0`, train-mean, linear map `x0 → x_T` |
| Uncertainty | Same cubic flow | 3-member ensemble + last-layer Bayesian linear | ensemble std / Gaussian NLL |
| Multimodal | Rasterized 8×8 phase tile + scalar sequence | Tiny ViT (4 patches) fused with a sequence MLP | persist last `z`, mean, linear on sequence stats |

Each family is split **by system id** (different ODE parameters), not by shuffling
timesteps of the same system. Train ids and holdout ids are disjoint.

## CPU smoke (bounded)

Default smoke config: 8 train / 4 holdout systems, 4 graph nodes, 8 steps,
hidden 8, 2 epochs, 1 torch thread, CPU, float32. RAM stays in the low tens of
MB because tensors are tiny.

```bash
# stdlib baselines only (works without torch)
python3 colab/learning_baselines.py --task baselines --quiet --json-out /tmp/btb_learn_baselines.json

# full optional accelerators (skips with exit 2 if torch is missing)
python3 colab/learning_baselines.py --task smoke --device cpu --threads 1 --epochs 2

# if a local env already has torch:
/tmp/btb_esm_venv/bin/python colab/learning_baselines.py --task all --device cpu --threads 1
```

JSON always includes `"official_biotwinbench_result": false` and the disclaimer.
Do not paste holdout MSE numbers onto the BioTwinBench leaderboard.

## Tests

```bash
python3 -m unittest tests.test_learning_baselines -v
```

Torch-backed cases are `@unittest.skipUnless` skipped when PyTorch is absent.
They force CPU and one thread.

## Scope limits

- No claims that a model “discovered biology” or beat an official suite.
- No clinical interpretation of oscillator states, phase tiles, or MSE.
- No closed-loop lab calls, no Colab remote execution from this CLI.
- Euler integration is a teaching unroll, not a production ODE solver.
