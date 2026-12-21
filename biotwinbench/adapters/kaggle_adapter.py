"""Kaggle Benchmarks SDK (`kaggle-benchmarks`) adapter for BioTwinBench.

Exports any BioTwinBench suite into a jupytext-formatted (`# %%`) `@kbench.task` Python
module strictly compliant with Kaggle's `write-kaggle-benchmarks` specification:
- `# %%` cell markers for Kaggle backing notebooks
- Slug-matched `@kbench.task(name="biotwinbench-<suite>")`
- `store_task=False` on inner per-item evaluation helper
- Isolated chat history per task via `kbench.chats.fork(...)`
- Top-level `.run(kbench.llm)` invocation (prevents Kaggle server-side silent no-op)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def export_kaggle_benchmark_script(suite: dict[str, Any], output_path: Path, *, private_split: bool = False) -> Path:
    """Write a Kaggle Benchmarks SDK (`kaggle b t push`-ready) Python file for a suite.

    When `private_split=True`, the exported script strips all gold answers from its public
    task loop and loads the hidden answer key exclusively from `BTB_SEALED_BUNDLE_DIR` +
    `BTB_SEAL_KEY` (server-side sealed vault), supporting prospective Kaggle private splits.
    """
    suite_id = suite["suite_id"]
    suite_slug = f"biotwinbench-{suite_id.replace('_', '-')}"
    suite_name = suite["name"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if private_split:
        template = f'''# %%
"""Kaggle Benchmarks SDK PRIVATE-SPLIT module for BioTwinBench: {suite_name}.

Hidden gold labels are NOT loaded from public repo files. Set server-side secrets:
    BTB_SEALED_BUNDLE_DIR=/kaggle/input/biotwinbench-sealed-{suite_id}
    BTB_SEAL_KEY=<secret-vault-key>
"""

import json
import os
import re
from pathlib import Path
from typing import Any

import kaggle_benchmarks as kbench

from biotwinbench.grader import grade_task
from biotwinbench.sealed import decrypt_vault, verify_sealed_bundle

SUITE_ID = {suite_id!r}
BUNDLE_DIR = Path(os.environ.get("BTB_SEALED_BUNDLE_DIR", f"./sealed_{{SUITE_ID}}"))
PKT_DIR = BUNDLE_DIR / "public_blind_packet" / SUITE_ID
PUBLIC_PACKET = json.loads((PKT_DIR / "blind_tasks.json").read_text(encoding="utf-8"))
verify_sealed_bundle(BUNDLE_DIR)


def _load_private_gold_map() -> dict[str, dict[str, Any]]:
    secret = os.environ.get("BTB_SEAL_KEY", "")
    if not secret:
        raise RuntimeError("BTB_SEAL_KEY environment secret is required for private-split grading.")
    verify_sealed_bundle(BUNDLE_DIR, secret_key=secret)
    vault = json.loads((BUNDLE_DIR / "sealed_gold.btbseal").read_text(encoding="utf-8"))
    unsealed = decrypt_vault(vault, secret)
    return {{t["id"]: t for t in unsealed["suite"]["tasks"]}}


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
    schema_hint = task.get("output_schema_hint", "Return a single JSON object matching the task prompt plus 'rationale'.")
    chunks = []
    for rel in task.get("data_files", []):
        fpath = PKT_DIR / rel
        if fpath.exists():
            if fpath.suffix.lower() in {{".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}}:
                chunks.append(f"### Image File: {{rel}} (binary image at {{fpath}})")
            else:
                chunks.append(f"### File: {{rel}}\\n```\\n{{fpath.read_text(encoding='utf-8').strip()}}\\n```")
    data_section = ("\\n\\n" + "\\n\\n".join(chunks)) if chunks else ""
    return (
        f"You are being evaluated on BioTwinBench ({{SUITE_ID}} PRIVATE SPLIT) task `{{task['id']}}`.\\n\\n"
        f"{{task['prompt']}}{{data_section}}\\n\\n"
        f"Output strictly valid JSON inside a ```json``` block.\\n{{schema_hint}}"
    )


# %%
@kbench.task(name="{suite_slug}-private-item", store_task=False)
def evaluate_single_item(llm, task_id: str) -> float:
    pub_task = next(t for t in PUBLIC_PACKET["tasks"] if t["id"] == task_id)
    with kbench.chats.fork(task_id):
        response = llm.prompt(_build_prompt(pub_task))
    parsed = _extract_json(str(response))
    if parsed is None:
        kbench.assertions.assert_fail(expectation=f"Task {{task_id}}: response must contain valid JSON.")
        return 0.0
    full_task = _load_private_gold_map()[task_id]
    result = grade_task(full_task, parsed, suite_id=SUITE_ID)
    for chk in result.checks:
        if not chk.passed:
            kbench.assertions.assert_fail(expectation=f"{{task_id}} [{{chk.name}}]: {{chk.message}}")
    return float(result.score)


# %%
@kbench.task(name="{suite_slug}-private")
def evaluate_suite(llm) -> float:
    scores: list[float] = []
    for task in PUBLIC_PACKET["tasks"]:
        run = evaluate_single_item.run(llm=llm, task_id=task["id"])
        scores.append(float(run.result) if run.result is not None else 0.0)
    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %%
evaluate_suite.run(kbench.llm)
'''
        output_path.write_text(template, encoding="utf-8")
        return output_path

    template = f'''# %%
"""Kaggle Benchmarks SDK module for BioTwinBench: {suite_name}.

Validate locally:
    kaggle b init -y
    python {output_path.name}

Push & run on Kaggle:
    kaggle b t push {suite_slug} -f {output_path.name} --wait
    kaggle b t run {suite_slug} -m gemini-3.5-flash --wait
"""

import json
import re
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
    schema_hint = task.get(
        "output_schema_hint",
        "Return a single JSON object matching the task prompt plus 'rationale'.",
    )
    data_section = ""
    if task.get("data_files"):
        chunks = []
        for rel in task["data_files"]:
            fpath = SUITE_DIR / rel
            if fpath.exists():
                if fpath.suffix.lower() in {{".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}}:
                    chunks.append(f"### Image File: {{rel}} (binary image at {{fpath}})")
                else:
                    chunks.append(f"### File: {{rel}}\\n```\\n{{fpath.read_text(encoding='utf-8').strip()}}\\n```")
        if chunks:
            data_section = "\\n\\n" + "\\n\\n".join(chunks)
    return (
        f"You are being evaluated on BioTwinBench ({{SUITE_ID}}) task `{{task['id']}}`.\\n\\n"
        f"{{task['prompt']}}{{data_section}}\\n\\n"
        f"Output strictly valid JSON inside a ```json``` block.\\n{{schema_hint}}"
    )


# %%
@kbench.task(name="{suite_slug}-item", store_task=False)
def evaluate_single_item(llm, task_id: str) -> float:
    """Evaluate one isolated BioTwinBench task and return deterministic score in [0.0, 1.0]."""
    task = next(t for t in SUITE["tasks"] if t["id"] == task_id)
    with kbench.chats.fork(task_id):
        response = llm.prompt(_build_prompt(task))
    parsed = _extract_json(str(response))
    if parsed is None:
        kbench.assertions.assert_fail(
            expectation=f"Task {{task_id}}: response must contain a valid JSON object."
        )
        return 0.0

    result = grade_task(task, parsed, suite_id=SUITE_ID)
    for chk in result.checks:
        if not chk.passed:
            kbench.assertions.assert_fail(
                expectation=f"{{task_id}} [{{chk.name}}]: {{chk.message}}"
            )
    return float(result.score)


# %%
@kbench.task(name="{suite_slug}")
def evaluate_suite(llm) -> float:
    """Evaluate all deterministic tasks in {suite_id} and return mean score in [0.0, 1.0]."""
    scores: list[float] = []
    for task in SUITE["tasks"]:
        run = evaluate_single_item.run(llm=llm, task_id=task["id"])
        scores.append(float(run.result) if run.result is not None else 0.0)
    mean_score = sum(scores) / len(scores) if scores else 0.0
    return round(mean_score, 4)


# %%
evaluate_suite.run(kbench.llm)
'''
    output_path.write_text(template, encoding="utf-8")
    return output_path
