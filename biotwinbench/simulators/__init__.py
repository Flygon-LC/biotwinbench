"""Full-lifecycle mechanistic biophysical simulation engines for BioTwinBench.

Provides open, reproducible, perturbation-capable human aging simulators:
- `telomere_engine`: Origin-to-death telomerase RNP biogenesis, single-molecule NAP/RAP
  catalysis, 92-chromosome-end stochastic erosion, M1/M2/ALT, and nucleo-mitochondrial
  TERT(Y707) feedback with novel intervention lab protocols.
- `polymerase_engine`: Full human polymerase ecosystem (7-state continuous-time kinetic
  proofreading Markov chain, dNTP pool & MMR saturation, [4Fe-4S] redox collapse & TLS/PolQ
  handoff, PolB BER-PARP1-NAD+ cascade, PolG/POLRMT mtDNA deletion drift, and RNAP II
  aging velocity vs R-loop multi-tissue trade-offs).
"""

from __future__ import annotations
