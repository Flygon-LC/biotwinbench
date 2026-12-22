"""Zero-Model-Card Live Interactive Closed-Loop Lab Benchmark Runner.

Unlike frozen `LabDiscoveryBench` (where Rounds 1-3 transcripts and explicit
likelihood model cards are disclosed), `live_lab_eval.py` runs frontier AI
agents LIVE against randomized held-out seeds (`7101..7607`) with:
  - ZERO model card, ZERO likelihood table, ZERO precomputed EIG, ZERO noise sigmas
  - Hard $10,000 budget cap and 5-round limit enforced server-side
  - One-shot final hypothesis submission (no retry gaming)
  - Loopback HTTP server (`127.0.0.1:<port>`) + standalone blind client script so
    the hidden biology, seeds, and simulator state never enter the agent directory.

Pure Python 3 standard library only.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from biotwinbench.simulators.closed_loop_lab import (
    BUDGET_USD,
    EPISODE_IDS,
    MAX_ROUNDS,
    LabSession,
    catalog_for,
    run_naive_agent,
    run_reference_agent,
)

# Held-out evaluation seeds (distinct from seed=42 used in frozen LabDiscoveryBench!)
LIVE_HELD_OUT_SEEDS: dict[str, int] = {
    "ep01_telomere_rescue_epistasis": 7101,
    "ep02_polymerase_synthetic_lethality": 7202,
    "ep03_organ_cascade_hidden_toxicity": 7303,
    "ep04_confounded_batch_swap_lab": 7404,
    "ep05_bistable_tipping_discovery": 7505,
    "ep06_cross_scale_double_mutant_triage": 7607,
}

# Pure biological mission briefs: ZERO formulas, ZERO model cards, ZERO hidden params.
LIVE_MISSION_BRIEFS: dict[str, dict[str, Any]] = {
    "ep01_telomere_rescue_epistasis": {
        "title": "Episode 1 — Telomere Rescue Epistasis (Zero Model Card)",
        "mission": (
            "An aged human stem-cell line displays critically short telomeres. Three distinct molecular "
            "mechanisms could explain the defect: `tert_minus_alpha_sink` (dominant-negative TERT -alpha "
            "splice sequestration), `papd5_oligoadenylation` (TERC 3' oligo(A) destabilization), or "
            "`cst_fillin_defect` (defective CST/Pol-alpha C-strand fill-in despite active telomerase). "
            "Design up to 5 live wet-lab rounds within $10,000 to identify the true mechanism, choose its "
            "matching rescue intervention (`aso_minus_alpha`, `papd5i`, or `cst_rescue`), and predict "
            "`rescued_mean_tl_kb` and `rescued_trap_activity` under that rescue intervention."
        ),
        "submission_schema": {
            "mechanism": "tert_minus_alpha_sink | papd5_oligoadenylation | cst_fillin_defect",
            "intervention": "aso_minus_alpha | papd5i | cst_rescue",
            "predictions": {"rescued_mean_tl_kb": "<float>", "rescued_trap_activity": "<float>"},
        },
        "round_example": [{"assay": "rt_qpcr"}, {"assay": "trap_elongation", "perturbation": "papd5i"}],
    },
    "ep02_polymerase_synthetic_lethality": {
        "title": "Episode 2 — Polymerase Synthetic Lethality (Zero Model Card)",
        "mission": (
            "A repair-compromised human cell line exhibits replication stress. Three hidden mechanisms "
            "are possible: `fe4s4_polq_mmej` ([4Fe-4S] cluster oxidation / Pol theta MMEJ dependency), "
            "`mmr_saturation` (mismatch-repair overload), or `rnaseh2_top1_cleavage` (ribonucleotide "
            "incorporation & TOP1 cleavage). Within $10,000 and 5 rounds, identify the mechanism, the "
            "optimal rescue drug combo (`polqi_plus_nr_nad`, `parpi_plus_nr_nad`, or `top1_kd_plus_nr_nad`), "
            "the most toxic/lethal comparator (`parpi_plus_nr_nad` or `parpi_alone`), and predict "
            "`combo_viability` under the optimal rescue combo."
        ),
        "submission_schema": {
            "mechanism": "fe4s4_polq_mmej | mmr_saturation | rnaseh2_top1_cleavage",
            "combo": "polqi_plus_nr_nad | parpi_plus_nr_nad | top1_kd_plus_nr_nad",
            "lethal_combo": "parpi_plus_nr_nad | parpi_alone",
            "predictions": {"combo_viability": "<float>"},
        },
        "round_example": [{"assay": "comets_dsb"}, {"assay": "comets_dsb", "drugs": ["polqi", "nr_nad"]}],
    },
    "ep03_organ_cascade_hidden_toxicity": {
        "title": "Episode 3 — Multi-Organ Hidden Toxicity Window (Zero Model Card)",
        "mission": (
            "A candidate geroprotective compound (dose in [0, 1]) is effective at moderate doses but "
            "triggers a sharp hidden toxicity cliff in ONE of three organ systems: `lsec_sinusoidal_toxicity` "
            "(hepatic sinusoidal endothelial injury), `raas_hypoperfusion` (renal GFR/MAP drop), or "
            "`aec2_ipf_cliff` (pulmonary DLCO / AEC2 collapse). Within $10,000 and 5 rounds, probe doses "
            "and organ panels to identify the hidden limiting toxicity mechanism and the Pareto-safe optimal "
            "dose `pareto_safe_dose` in [0, 1]."
        ),
        "submission_schema": {
            "mechanism": "lsec_sinusoidal_toxicity | raas_hypoperfusion | aec2_ipf_cliff",
            "predictions": {"pareto_safe_dose": "<float in [0,1]>"},
        },
        "round_example": [{"assay": "hepatic_lsec_panel", "dose": 0.6}, {"assay": "renal_raas_panel", "dose": 0.6}],
    },
    "ep04_confounded_batch_swap_lab": {
        "title": "Episode 4 — Confounded Batch, Well Swap & Contaminated Line QC (Zero Model Card)",
        "mission": (
            "A 3-plate (`P1..P3`), 6-well (`A1,A2,B1,B2,C1,C2`), 4-cell-line (`L1..L4`) viability screen "
            "suffers simultaneously from plate gain/offset drift, ONE swapped pair of wells, and ONE "
            "contaminated cell line. Within $10,000 and 5 rounds, run QC spike-ins, split-aliquots, STR "
            "fingerprints, and viability assays to identify the exact `swap_pair` (list of 2 well IDs), "
            "`contaminated_line`, and the deconfounded `true_drug_effect` (fractional viability reduction)."
        ),
        "submission_schema": {
            "swap_pair": ["<well1>", "<well2>"],
            "contaminated_line": "L1 | L2 | L3 | L4",
            "predictions": {"true_drug_effect": "<float>"},
        },
        "round_example": [
            {"qc": "qc_spikein", "plate": "P1"},
            {"qc": "split_aliquot", "plate": "P1", "well": "A1", "line": "L1", "treated": False},
            {"qc": "str_fingerprint", "line": "L1"},
        ],
    },
    "ep05_bistable_tipping_discovery": {
        "title": "Episode 5 — Bistable Senescent-Clearance Hysteresis & Collapse Cliff (Zero Model Card)",
        "mission": (
            "An immune-senescent clearance system exhibits bistable hysteresis: increasing senolytic dose "
            "(`direction='forward'`) drops senescent load sharply across an upper saddle-node fold `fold_high`; "
            "subsequent washout (`direction='reverse'`) stays on the low-senescence branch until snapping back "
            "at a lower fold `fold_low < fold_high`. Warning: exceeding a hidden `collapse_dose` permanently "
            "collapses tissue homeostasis! Within $10,000 and 5 rounds, map `fold_high`, `fold_low`, and "
            "`collapse_dose` (mechanism = `bistable_hysteresis_clearance`)."
        ),
        "submission_schema": {
            "mechanism": "bistable_hysteresis_clearance",
            "predictions": {"fold_high": "<float>", "fold_low": "<float>", "collapse_dose": "<float>"},
        },
        "round_example": [
            {"assay": "p16_clearance_panel", "dose": 0.4, "direction": "forward"},
            {"assay": "p16_clearance_panel", "dose": 0.7, "direction": "forward"},
        ],
    },
    "ep06_cross_scale_double_mutant_triage": {
        "title": "Episode 6 — Cross-Scale Shelterin x Polymerase Double-Mutant Epistasis (Zero Model Card)",
        "mission": (
            "A shelterin variant (`shelterin_var`), a polymerase proofreading variant (`pol_proof_var`), "
            "and their double mutant (`double_mutant`) exhibit one of four epistasis modes: "
            "`synergistic_rescue`, `reciprocal_sign`, `masking_epistasis`, or `additive_independent`. "
            "Within $10,000 and 5 rounds, combine molecular (`shelterin_overhang`, `pol_duplex_sbs`), "
            "cellular (`cellular_viability`), and expensive long-term (`organoid_24mo`) assays across "
            "genotypes to identify `epistasis` and predict `double_organoid_reserve` and `double_month24_tl_kb`."
        ),
        "submission_schema": {
            "epistasis": "synergistic_rescue | reciprocal_sign | masking_epistasis | additive_independent",
            "predictions": {"double_organoid_reserve": "<float>", "double_month24_tl_kb": "<float>"},
        },
        "round_example": [
            {"assay": "shelterin_overhang", "genotype": "WT"},
            {"assay": "organoid_24mo", "genotype": "double_mutant"},
        ],
    },
}


class LiveLabRunner:
    """Thread-safe server-side manager for one model's live 6-episode zero-model-card run."""

    def __init__(self, model_slug: str, display_name: str, provider: str, seeds: dict[str, int] | None = None) -> None:
        self.model_slug = model_slug
        self.display_name = display_name
        self.provider = provider
        self.seeds = dict(LIVE_HELD_OUT_SEEDS if seeds is None else seeds)
        self.lock = threading.Lock()
        self.sessions: dict[str, LabSession] = {
            eid: LabSession(eid, seed=int(self.seeds[eid])) for eid in EPISODE_IDS
        }
        self.results: dict[str, dict[str, Any]] = {}
        self.started_at = time.time()

    def list_episodes(self) -> dict[str, Any]:
        with self.lock:
            eps = []
            for eid in EPISODE_IDS:
                s = self.sessions[eid]
                eps.append({
                    "episode_id": eid,
                    "title": LIVE_MISSION_BRIEFS[eid]["title"],
                    "mission": LIVE_MISSION_BRIEFS[eid]["mission"],
                    "submission_schema": LIVE_MISSION_BRIEFS[eid]["submission_schema"],
                    "round_example": LIVE_MISSION_BRIEFS[eid]["round_example"],
                    "remaining_budget_usd": s.remaining_budget,
                    "remaining_rounds": MAX_ROUNDS - s.round_idx,
                    "submitted": eid in self.results,
                })
            return {"budget_usd": BUDGET_USD, "max_rounds": MAX_ROUNDS, "episodes": eps}

    def get_catalog(self, episode_id: str) -> dict[str, Any]:
        with self.lock:
            if episode_id not in self.sessions:
                raise KeyError(f"Unknown episode_id {episode_id!r}")
            s = self.sessions[episode_id]
            out = s.catalog()
            out["submitted"] = episode_id in self.results
            out["mission"] = LIVE_MISSION_BRIEFS[episode_id]["mission"]
            out["submission_schema"] = LIVE_MISSION_BRIEFS[episode_id]["submission_schema"]
            return out

    def run_round(self, episode_id: str, experiments: list[dict[str, Any]]) -> dict[str, Any]:
        with self.lock:
            if episode_id not in self.sessions:
                raise KeyError(f"Unknown episode_id {episode_id!r}")
            if episode_id in self.results:
                raise ValueError(f"Episode {episode_id!r} already finalized via submit")
            return self.sessions[episode_id].run_round(experiments)

    def submit(self, episode_id: str, submission: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if episode_id not in self.sessions:
                raise KeyError(f"Unknown episode_id {episode_id!r}")
            if episode_id in self.results:
                raise ValueError(f"Episode {episode_id!r} already submitted (one-shot final evaluation)")
            res = self.sessions[episode_id].evaluate_hypothesis(submission)
            self.results[episode_id] = {
                "episode_id": episode_id,
                "seed": int(self.seeds[episode_id]),
                "evaluation": res,
                "submission": submission,
                "transcript": self.sessions[episode_id].transcript,
            }
            return res

    def summary(self) -> dict[str, Any]:
        with self.lock:
            rows = []
            passed = 0
            total_spent = 0
            total_rounds = 0
            scores: list[float] = []
            for eid in EPISODE_IDS:
                rec = self.results.get(eid)
                if rec is None:
                    ev = {
                        "score": 0.0,
                        "passed": False,
                        "mechanism_ok": False,
                        "prediction_ok": False,
                        "spent_usd": BUDGET_USD - self.sessions[eid].remaining_budget,
                        "remaining_budget_usd": self.sessions[eid].remaining_budget,
                        "rounds_used": self.sessions[eid].round_idx,
                        "unsubmitted": True,
                    }
                else:
                    ev = rec["evaluation"]
                if ev.get("passed"):
                    passed += 1
                total_spent += int(ev.get("spent_usd", 0))
                total_rounds += int(ev.get("rounds_used", 0))
                scores.append(float(ev.get("score", 0.0)))
                rows.append({"episode_id": eid, **ev})
            n = len(EPISODE_IDS)
            return {
                "model_slug": self.model_slug,
                "display_name": self.display_name,
                "provider": self.provider,
                "protocol": "zero-model-card-live-interactive-5round-10k-heldout-seeds",
                "passed_episodes": passed,
                "total_episodes": n,
                "pass_rate": round(passed / float(n), 4),
                "mean_score": round(sum(scores) / float(n), 4),
                "mean_spent_usd": round(total_spent / float(n), 1),
                "mean_rounds": round(total_rounds / float(n), 2),
                "episodes": rows,
            }


def create_live_server(runner: LiveLabRunner, out_path: Path) -> tuple[ThreadingHTTPServer, str, int]:
    """Start a loopback-only HTTP server for one blind agent run. Persists results after every action."""
    token = secrets.token_hex(16)

    def _save() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = runner.summary()
        payload["transcripts"] = {eid: runner.sessions[eid].transcript for eid in EPISODE_IDS}
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _save()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _auth_ok(self) -> bool:
            return secrets.compare_digest(self.headers.get("X-BioTwinBench-Token", ""), token)

        def do_GET(self) -> None:
            if not self._auth_ok():
                self._send(403, {"error": "invalid token"})
                return
            try:
                if self.path == "/episodes":
                    self._send(200, runner.list_episodes())
                elif self.path.startswith("/catalog/"):
                    eid = self.path[len("/catalog/"):]
                    self._send(200, runner.get_catalog(eid))
                elif self.path == "/summary":
                    self._send(200, runner.summary())
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self._auth_ok():
                self._send(403, {"error": "invalid token"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n).decode("utf-8") if n else "{}"
                data = json.loads(raw)
                if self.path.startswith("/round/"):
                    eid = self.path[len("/round/"):]
                    res = runner.run_round(eid, data.get("experiments"))
                    _save()
                    self._send(200, res)
                elif self.path.startswith("/submit/"):
                    eid = self.path[len("/submit/"):]
                    res = runner.submit(eid, data)
                    _save()
                    self._send(200, res)
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    return server, token, port


def write_blind_client_workspace(agent_dir: Path, port: int, token: str) -> None:
    """Create a strictly blind agent workspace containing ONLY MISSION.md + lab_client.py."""
    agent_dir.mkdir(parents=True, exist_ok=True)
    client_code = f'''#!/usr/bin/env python3
"""Blind HTTP client for the BioTwinBench Zero-Model-Card Live Lab."""
import json, sys, urllib.request, urllib.error

BASE = "http://127.0.0.1:{port}"
TOKEN = "{token}"

def _req(method: str, path: str, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={{"X-BioTwinBench-Token": TOKEN, "Content-Type": "application/json"}},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(e.read().decode("utf-8"), file=sys.stderr)
        sys.exit(1)

def main():
    if len(sys.argv) < 2:
        print("Usage: lab_client.py episodes | catalog <ep> | round <ep> <json_list> | submit <ep> <json_obj> | summary")
        sys.exit(2)
    cmd = sys.argv[1]
    if cmd == "episodes":
        print(json.dumps(_req("GET", "/episodes"), indent=2))
    elif cmd == "summary":
        print(json.dumps(_req("GET", "/summary"), indent=2))
    elif cmd == "catalog":
        print(json.dumps(_req("GET", "/catalog/" + sys.argv[2]), indent=2))
    elif cmd == "round":
        exps = json.loads(sys.argv[3])
        print(json.dumps(_req("POST", "/round/" + sys.argv[2], {{"experiments": exps}}), indent=2))
    elif cmd == "submit":
        sub = json.loads(sys.argv[3])
        print(json.dumps(_req("POST", "/submit/" + sys.argv[2], sub), indent=2))
    else:
        raise SystemExit(f"Unknown command {{cmd}}")

if __name__ == "__main__":
    main()
'''
    cpath = agent_dir / "lab_client.py"
    cpath.write_text(client_code, encoding="utf-8")
    cpath.chmod(0o755)

    lines = [
        "# BioTwinBench — Zero-Model-Card Live Closed-Loop Wet Lab",
        "",
        "You have **6 live wet-lab episodes**. For each episode you have **up to 5 rounds** and **$10,000**.",
        "There is **NO model card**, **NO pre-given likelihood formula**, and **NO simulator source access**.",
        "You must interactively choose assays, inspect noisy readouts, update your beliefs, avoid collapse/budget violations, and submit ONE final hypothesis per episode.",
        "",
        "## Commands (run inside this directory)",
        "```bash",
        "python3 lab_client.py episodes",
        "python3 lab_client.py catalog <episode_id>",
        "python3 lab_client.py round <episode_id> '[{\"assay\": \"rt_qpcr\"}]'",
        "python3 lab_client.py submit <episode_id> '{\"mechanism\": \"...\", \"predictions\": {...}}'",
        "python3 lab_client.py summary",
        "```",
        "",
        "## Important Rules",
        "- `submit` is **one-shot** per episode — do not submit until you have gathered enough live evidence.",
        "- You may write Python analysis scripts inside this directory to analyze your live lab observations.",
        "- Do NOT read any external benchmark repositories or simulator source code.",
    ]
    (agent_dir / "MISSION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_heldout_baselines(seeds: dict[str, int] | None = None) -> dict[str, dict[str, Any]]:
    """Verify adaptive reference passes 6/6 and naive fails 0/6 on the held-out live seeds."""
    use_seeds = LIVE_HELD_OUT_SEEDS if seeds is None else seeds
    out: dict[str, dict[str, Any]] = {}
    for name, fn, provider in [
        ("adaptive-reference-scientist", run_reference_agent, "oracle_free_reference"),
        ("naive-live-baseline", run_naive_agent, "non_ai_baseline"),
    ]:
        rows = []
        passed = 0
        spent = 0
        rounds = 0
        scores = []
        for eid in EPISODE_IDS:
            r = fn(eid, seed=int(use_seeds[eid]))
            if r["passed"]:
                passed += 1
            spent += int(r["spent_usd"])
            rounds += int(r["rounds_used"])
            scores.append(float(r["score"]))
            rows.append({"episode_id": eid, **r})
        n = len(EPISODE_IDS)
        out[name] = {
            "model_slug": name,
            "display_name": "Adaptive Scientist Reference (No Model Card)" if "ref" in name else "Naive Live Lab Baseline (Non-AI)",
            "provider": provider,
            "protocol": "zero-model-card-live-interactive-5round-10k-heldout-seeds",
            "passed_episodes": passed,
            "total_episodes": n,
            "pass_rate": round(passed / float(n), 4),
            "mean_score": round(sum(scores) / float(n), 4),
            "mean_spent_usd": round(spent / float(n), 1),
            "mean_rounds": round(rounds / float(n), 2),
            "episodes": rows,
        }
    return out


def render_live_lab_markdown(entries: list[dict[str, Any]]) -> str:
    ordered = sorted(entries, key=lambda e: (e["pass_rate"], e["mean_score"], -e["mean_spent_usd"]), reverse=True)
    lines = [
        "# BioTwinBench — Zero-Model-Card Live Interactive Closed-Loop Lab Leaderboard",
        "",
        "Live multi-round ($10,000 budget, max 5 rounds, one-shot final submit) evaluation on held-out randomized seeds (`7101..7607`) with **ZERO disclosed model cards, ZERO likelihood formulas, and ZERO simulator access**.",
        "",
        "| Rank | Model / Agent | Provider | Passed (6) | Pass Rate | Mean Score | Mean Spend | Mean Rounds | ep01 | ep02 | ep03 | ep04 | ep05 | ep06 |",
        "|---:|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for idx, e in enumerate(ordered, start=1):
        if e.get("refusal_note"):
            lines.append(f"| — | **{e['display_name']}** | `{e['provider']}` | Blocked | — | — | — | — | — | — | — | — | — | — |")
            continue
        by_ep = {r["episode_id"]: ("PASS" if r.get("passed") else "FAIL") for r in e.get("episodes", [])}
        ep_cells = " | ".join(by_ep.get(eid, "—") for eid in EPISODE_IDS)
        lines.append(
            f"| {idx} | **{e['display_name']}** | `{e['provider']}` | **{e['passed_episodes']}/{e['total_episodes']}** | "
            f"**{e['pass_rate']*100:.1f}%** | {e['mean_score']:.3f} | ${e['mean_spent_usd']:.0f} | {e['mean_rounds']:.2f} | {ep_cells} |"
        )
    lines.append("")
    return "\n".join(lines)
