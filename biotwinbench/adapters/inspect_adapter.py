"""UK AISI `inspect_ai` / Harbor container adapter for BioTwinBench."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def export_inspect_suite(suite: dict[str, Any], output_path: Path) -> Path:
    """Export a BioTwinBench suite as an `inspect_ai` Task file (Snorkel OBG / UK AISI Inspect compatible)."""
    suite_id = suite["suite_id"]
    suite_name = suite["name"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    script = f'''"""Auto-generated UK AISI Inspect (`inspect_ai`) task module for BioTwinBench: {suite_name}.

Run with Inspect AI installed:
    pip install inspect-ai
    inspect eval {output_path.name} --model google/gemini-2.5-pro
"""

from __future__ import annotations

import json
import re
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import generate

from biotwinbench.grader import grade_task
from biotwinbench.loader import load_suite

SUITE_ID = {suite_id!r}
SUITE, SUITE_DIR = load_suite(SUITE_ID)
TASKS_BY_ID = {{t["id"]: t for t in SUITE["tasks"]}}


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


def _build_samples() -> list[Sample]:
    samples: list[Sample] = []
    for t in SUITE["tasks"]:
        data_parts = []
        image_paths = []
        for rel in t.get("data_files", []):
            fp = SUITE_DIR / rel
            if fp.exists():
                if fp.suffix.lower() in {{".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}}:
                    image_paths.append(str(fp))
                    data_parts.append(f"### Image File: {{rel}} (attached multimodal image)")
                else:
                    data_parts.append(f"### File: {{rel}}\\n```\\n{{fp.read_text(encoding='utf-8').strip()}}\\n```")
        extra = ("\\n\\n" + "\\n\\n".join(data_parts)) if data_parts else ""
        hint = t.get("output_schema_hint", "Return a single valid JSON object inside a ```json``` block.")
        text_prompt = f"{{t['prompt']}}{{extra}}\\n\\n{{hint}}"
        if image_paths:
            from inspect_ai.model import ChatMessageUser, ContentImage, ContentText

            content: list[Any] = [ContentText(text=text_prompt)] + [ContentImage(image=p) for p in image_paths]
            sample_input: Any = [ChatMessageUser(content=content)]
        else:
            sample_input = text_prompt
        samples.append(
            Sample(
                id=t["id"],
                input=sample_input,
                target=json.dumps(t["gold"]),
                metadata={{"suite_id": SUITE_ID, "family": t["family"], "task_type": t["task_type"], "images": image_paths}},
            )
        )
    return samples


@scorer(metrics=[mean()])
def biotwinbench_scorer() -> Scorer:
    async def score(state, target: Target) -> Score:
        task_id = state.sample_id
        task_def = TASKS_BY_ID[task_id]
        parsed = _extract_json(state.output.completion or "")
        res = grade_task(task_def, parsed, suite_id=SUITE_ID)
        return Score(
            value=res.score,
            answer=state.output.completion,
            explanation=json.dumps(res.to_dict()),
        )

    return score


@task
def biotwinbench_{suite_id.replace("-", "_")}() -> Task:
    return Task(
        dataset=_build_samples(),
        solver=[generate()],
        scorer=biotwinbench_scorer(),
    )
'''
    output_path.write_text(script, encoding="utf-8")
    return output_path
