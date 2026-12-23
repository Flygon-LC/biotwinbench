# Try an Individual change forecast

Can your method predict which people will gain or lose more strength than their peers? You can score the three Individual change tests locally with Python 3.11 or newer. No accounts, downloads of participant records or extra packages are needed after checkout.

## Run the starter

From the root of a fresh checkout, run

```sh
python3 -m biotwinbench.cli personal --init my-run
(cd my-run && python3 -B personal_engine.py)
python3 -m biotwinbench.cli personal --submission my-run/answer.json
```

The second command checks the development fit. The last one evaluates the policy on the published test summaries. The starter fits ridge regression with a unit penalty. Repeating the last observation is a separate reference worth 50 points.

## Try one change

For example, increase the penalty on blood measurements and simulator projections to pull their coefficients closer to zero. Keep the other penalties, widths and shifts fixed.

```sh
python3 - <<'PY'
import json
from pathlib import Path

folder = Path("my-run")
packet = json.loads((folder / "packet.json").read_text())
path = folder / "answer.json"
answer = json.loads(path.read_text())
answer["hypothesis"] = "Heavy shrinkage on blood and simulator features may reduce noise in small samples."
for panel, rules in answer["models"].items():
    for i, feature in enumerate(packet["panels"][panel]["features"]):
        if feature.startswith(("marker:", "markerChange:", "original:", "combined:")):
            for rule in rules:
                rule["penalty"][i] = 10
path.write_text(json.dumps(answer))
PY
(cd my-run && python3 -B personal_engine.py)
python3 -m biotwinbench.cli personal --submission my-run/answer.json
```

Compare the full score with the two refits. The restricted fit leaves out blood and simulation inputs. The local fit only sees demographics and the outcome's own history. [The packet instructions](../../evals/personal/INSTRUCTIONS.md) give the feature order, bounds and scoring rules.

## Share a method

Use a folder named `community/personal/<name>/` in your fork. Include the answer, the command to recreate it and a README describing assumptions, development choices, any test feedback you used, and limitations. Keep records and identifiers out of your submission. You can propose a pull request. These runs are unranked because the test summaries are public. No command uploads data or alters the official leaderboard.

To replay the archived Overall scores, run `python3 -m biotwinbench.cli personal --check`. [Transfer](../../spec/transfer_results.md) has its own starter and check.
