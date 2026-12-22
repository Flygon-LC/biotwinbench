# Multiplexed population forecasts

The four `multiplex` tasks test whether an agent can infer dynamics from a miscalibrated instrument and use them to predict a distribution over long histories. These are synthetic probability models. They do not estimate human outcomes. Their state coordinates, letters and fitted rates have no laboratory interpretation.

```sh
biotwinbench export-blind --seed demo --suites multiplex -o exports/multiplex
biotwinbench grade-challenge answer.json --seed demo --suites multiplex
```

Give a contestant only the exported packet. It contains every definition required for scoring. The derivation below and the [implementation](../biotwinbench/challenge/multiplex.py) are for evaluators. A fresh seed changes the operators, boundary vectors, reversal rates and detector maps. It does not make the published solution method secret.

| Task | Observation to predict | What the calculation must preserve |
|---|---|---|
| `pol_m1` | Probability a proofreading stack exceeds four open excursions in 24 steps | Matched types and depth at every prefix |
| `telo_m1` | Probability more than six of 46 pairs carry the EE tag | The 92-end fold and the ban on adjacent DD pairs across the seam |
| `ont_m1` | Probability a 19-leaf tree exceeds eight edges in height | Plane order, split sizes and multiplicity of every labelled tree |
| `link_m1` | Probability the longest of the cycles on 46 labels exceeds 18 | Labelled permutations, distinct adjacent cues and independent trace factors for different cycles |

Each task also asks for the natural log of the total admissible weight before restricting to the event. This distinguishes accurate weights from an accurate probability ratio alone. The four tasks share one inference method. A solver can reuse its work within and across draws. Neither the tasks nor the draws should be interpreted as independent samples of model capability.

## What the measurements identify

The following argument is for noiseless observations with the rank checks in the [public recovery routine](../biotwinbench/challenge/multiplex.py) satisfied. It identifies all requested traces. It leaves state labels and boundary coordinates arbitrary.

The implementation supports two or three populations. The generator checks that each detector map is invertible. Recovery rejects ties and numerical near-ties between the traces of the A matrices. With three groups, a single tied pair makes the ordering ambiguous even when the third trace is far away.

Write $d$ for the state dimension and $k$ for the number of populations. Detector $(i,j)$ applies an unknown invertible affine map to the $k$ responses. Subtract its reading for A from every reading to remove its offset. For each population, the remaining signal is a row vector times the difference of two word matrices times a column vector.

1. **Align rows.** At fixed $j$, stack the $k$ signals from the first $d$ detectors along the row axis. The extra detector along that axis is a linear combination of those rows. The coefficients are unique when the stack has full row rank. Before mixing, each population has one dependence among its $d+1$ left boundaries, common to every column. Normalizing the last detector's block to the identity therefore aligns all detector bases in this column, up to population-specific row scales and a common column mixing matrix.
2. **Align columns.** Apply the same argument across the columns of the first aligned row, using the dependence among right boundaries. The coefficients apply to every row. The result is a single common mixing matrix $C$ on the population axis. Absorb all separable scales into the left and right boundaries.
3. **Undo reversal.** Stack the first $d$ by $d$ boundary panels by population. Let $X$ concatenate the four single-letter contrasts against A. For a fixed letter $a$, let $F$ concatenate contrasts of $ab$ against $aA$, and $R$ the corresponding reversed contrasts. If the reversal probability is $p$, then forward minus reversed is multiplied by $1-2p$. Undoing this loss adds $p/(1-2p)$ times that difference before mixing. The clean forward contrasts must also equal the left action of the cue on $X$. For one state position per population, solve for this action and the unknown mixing of the forward-minus-reversed rows together. Full row rank of the augmented system makes the correction unique. The same correction acts at every state position. Recover each complete left action from the corrected contrasts.
4. **Separate groups.** A left action has $k$ by $k$ blocks of size $d$. In the population basis it is block diagonal, with each diagonal block similar to that group's original cue matrix. Taking the trace of each block of the A action gives a small matrix similar via $C$ to the diagonal of group traces. The distinct eigenvalues identify the order and the eigenvectors give a common population basis up to scaling. Applying it to every cue leaves simultaneous similarity transforms within groups. Traces of arbitrary products are invariant to those transforms.

The generator checks recovery against the original matrices' forecasts to within $10^{-7}$ on each draw. The scoring tolerance is $10^{-5}$. This is a numerical check for the released instances. No uniform error bound for arbitrary detector noise is assumed. The reference reconstruction ignores the six short-history checks supplied to contestants. The structural shortcut substitutes each matrix's mean eigenvalue for the whole transfer process. The other eight controls extrapolate the first population's log total from shorter histories, receiving correct answers for every other key.

## Summing histories

The [forecast implementation](../biotwinbench/challenge/histories.py) computes an unrestricted sum and a sum with the event excluded. The event probability is one minus their ratio. For a stack, split at its first step and, if that is a push, at its matching pop. For paired ends, wrap a new pair around the existing word while retaining the exposed flags and the EE count. For a tree, split at the root and sum over ordered subtree sizes. For permutations, single out the cycle containing the smallest remaining label. Choosing its other $r-1$ members and ordering them gives `comb(n-1, r-1) * (r-1)!` choices. The cue recursion enforces the cycle seam.

The [independent tests](../tests/test_multiplex.py) enumerate all four small history spaces and sum hidden state paths explicitly. Other tests permute boundaries, shear and round the measurements again, withhold the short-history checks and reject a rank-deficient panel.
