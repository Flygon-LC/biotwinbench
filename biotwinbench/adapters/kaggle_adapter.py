"""Kaggle Benchmarks SDK (`kaggle-benchmarks`) adapter for BioTwinBench.

Exports any BioTwinBench suite into a runnable `@kbench.task` Python module compatible
with `kaggle-benchmarks` (Kaggle/Google DeepMind Benchmark Fund format).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from an LLM response string."""
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    raw = fenced.group(1) if fenced else text.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def export_kaggle_benchmark_script(suite: dict[str, Any], output_path: Path) -> Path:
    """Write a standalone Kaggle Benchmarks SDK Python file for a BioTwinBench suite."""
    suite_id = suite["suite_id"]
    suite_name = suite["name"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    template = f'''"""Auto-generated Kaggle Benchmarks SDK module for BioTwinBench: {suite_name}.

Run locally with `kaggle-benchmarks` installed:
    pip install kaggle-benchmarks
    python {output_path.name}
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import kaggle_benchmarks as kbench

from biotwinbench.grader import grade_task
from biotwinbench.loader import load_suite

SUITE_ID = {suite_id!r}
SUITE, SUITE_DIR = load_suite(SUITE_ID)


def _extract_json(text: str) -> dict[str, Any] | None:
    fenced = re.search(r"```(?:json)?\\s*(\\{{[\\s\\S]*?\\}})\\s*```", text)
    raw = fenced.group(1) if fenced else text.strip()
    start, end = raw.find("{{"), raw.rfind("}}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(raw[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _build_prompt(task: dict[str, Any]) -> str:
    schema_hint = task.get("output_schema_hint", "Return a single JSON object with keys required by the prompt plus 'rationale'.")
    data_section = ""
    if task.get("data_files"):
        chunks = []
        for rel in task["data_files"]:
            fpath = SUITE_DIR / rel
            if fpath.exists():
                chunks.append(f"### File: {{rel}}\\n```\\n{{fpath.read_text(encoding='utf-8').strip()}}\\n```")
        if chunks:
            data_section = "\\n\\n" + "\\n\\n".join(chunks)
    return (
        f"You are being evaluated on BioTwinBench ({{SUITE_ID}}) task `{{task['id']}}`.\\n\\n"
        f"{{task['prompt']}}{{data_section}}\\n\\n"
        f"Output strictly valid JSON inside a ```json``` block.\\n{{schema_hint}}"
    )


@kbench.task(name=f"biotwinbench_{{SUITE_ID}}_task")
def evaluate_single_task(llm, task_id: str) -> float:
    """Evaluate one BioTwinBench task and return its deterministic score in [0.0, 1.0]."""
    task = next(t for t in SUITE["tasks"] if t["id"] == task_id)
    response = llm.prompt(_build_prompt(task))
    parsed = _extract_json(str(response))
    if parsed is None:
        kbench.assertions.assert_fail(expectation=f"Task {{task_id}}: response must contain a valid JSON object.")
        return 0.0

    result = grade_task(task, parsed, suite_id=SUITE_ID)
    for chk in result.checks:
        if not chk.passed:
            kbench.assertions.assert_fail(expectation=f"{{task_id}} [{{chk.name}}]: {{chk.message}}")
    return float(result.score)


@kbench.task(name=f"biotwinbench_{{SUITE_ID}}_suite")
def evaluate_full_suite(llm) -> tuple[float, float]:
    """Run all tasks in {{SUITE_ID}} and return (mean_score, pass_rate)."""
    scores: list[float] = []
    passed = 0
    for task in SUITE["tasks"]:
        response = llm.prompt(_build_prompt(task))
        parsed = _extract_json(str(response))
        res = grade_task(task, parsed, suite_id=SUITE_ID)
        scores.append(res.score)
        if res.passed:
            passed += 1
    mean_score = sum(scores) / len(scores) if scores else 0.0
    pass_rate = passed / len(scores) if scores else 0.0
    return (round(mean_score, 4), round(pass_rate, 4))


if __name__ == "__main__":
    # Run the first task as a local smoke test against the configured Kaggle default LLM
    first_id = SUITE["tasks"][0]["id"]
    print(f"Running smoke task {{first_id}} on Kaggle Benchmarks SDK...")
    evaluate_single_task.run(llm=kbench.llm, task_id=first_id)
'''
    output_path.write_text(template, encoding="utf-8")
    return output_path
