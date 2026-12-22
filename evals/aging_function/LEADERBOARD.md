# Organ function across survey cycles

[Interactive scores](https://labs.flygonlc.com/aging/bench#function) · [Protocol](../../spec/function_plan.md) · [Sources](../../spec/function_sources.md) · [Findings](../../spec/function_results.md) · [Sensitivity checks](diagnostics.json)

Higher scores are better. Average the three held-out R² values equally, multiply by 100 and floor the total at zero. The change is in points over the common body reference. Errors are root mean square errors in the units measured. Lower errors are better. Controls are unranked.

| Rank | Model | Score / 100 | Change | Knee N | Lung mL | Grip kg |
|---:|---|---:|---:|---:|---:|---:|
| 1 | [GPT-6.3 Astra](submissions/astra.json) | 57.6395 | +1.0628 | 81.059 | 498.148 | 11.576 |
| 2 | [Gemini 4 Neon](submissions/neon.json) | 57.6018 | +1.0251 | 81.099 | 498.193 | 11.586 |
| 3 | [Claude Fable 5.2](submissions/fable.json) | 57.5379 | +0.9612 | 81.157 | 497.747 | 11.621 |
| 4 | [Claude Opus 5.6](submissions/opus.json) | 57.5300 | +0.9533 | 81.151 | 498.538 | 11.601 |
| 5 | [Gemini 4 Carbon](submissions/carbon.json) | 57.5229 | +0.9462 | 81.158 | 498.820 | 11.595 |
| 6 | [Abliterated Large v2](submissions/abliterated.json) | 57.1376 | +0.5609 | 81.881 | 499.019 | 11.637 |
| 7 | [Grok 4.7](submissions/grok.json) | 57.0330 | +0.4563 | 82.130 | 499.441 | 11.625 |
| Control | Body measures | 56.5767 | +0.0000 | 81.685 | 504.850 | 11.786 |
| Control | Blood only | 57.5062 | +0.9295 | 81.318 | 497.963 | 11.597 |
| Control | Blood × age | 56.9801 | +0.4034 | 82.262 | 499.479 | 11.623 |
| Control | Blood × tissue state | 56.9181 | +0.3414 | 82.340 | 499.752 | 11.630 |

## Limits

- The public NHANES data may be familiar. Entrants received only aggregate statistics from earlier cycles. The later cycles contain different participants. These scores describe the selected samples aged 50–69, with no survey weighting.
- Every model starts with the same prediction from age, sex, height, weight and smoking history. Blood controls also include this reference. The simulator assigned tissue state by age. The survey did not count senescent cells.
- Separate GPT-6.3 Astra sessions administered and entered the round. The administrator had access to the public outcomes. Isolation relied on instructions in fresh folders on a shared machine. The four-minute target was advisory and some entrants exceeded it.
- The provider blocked the first Opus request before it produced an answer. The one allowed retry used the same packet in a fresh folder.
- Several entrants recognized NHANES and used prior knowledge of marker associations. None reported recalling the held-out results. Most questioned whether the simulation added information beyond age. The challenge scores coefficient selection for a fixed set of features. It cannot establish whole-body simulation accuracy.
