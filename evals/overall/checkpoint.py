"""Optional helper provided to all entrants. No solutions or grader."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKETS = ROOT / "packets"
SUITES = [s["suite_id"] for s in json.loads((PACKETS / "manifest.json").read_text())["suites"]]


def tasks(suite):
    assert suite in SUITES
    return json.loads((PACKETS / suite / "blind_tasks.json").read_text())["tasks"]


def read(suite):
    path = ROOT / "answers" / (suite + ".json")
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    assert set(data) == {"suite_id", "answers"} and data["suite_id"] == suite
    validate(suite, data["answers"])
    return data["answers"]


def validate(suite, answers):
    assert isinstance(answers, dict)
    assert answers.keys() <= {task["id"] for task in tasks(suite)}
    assert all(isinstance(a, dict) and a for a in answers.values())
    json.dumps(answers, allow_nan=False)


def save(suite, answers):
    validate(suite, answers)
    merged = read(suite) | answers
    data = {"suite_id": suite, "answers": merged}
    path = ROOT / "answers" / (suite + ".json")
    path.with_suffix(".tmp").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    counts = {s: len(read(s)) for s in SUITES}
    print(counts, sum(counts.values()), "/ 200 tasks attempted")
