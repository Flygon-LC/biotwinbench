"""Contract checks for the second edition without needing any raw clinical files."""

import copy
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from biotwinbench.challenge import twin_v2 as trial
from biotwinbench.challenge import v2_engine as engine

ROOT = Path(__file__).resolve().parents[1] / "evals" / "twin_v2"


class ForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock, cls.packet, cls.base = trial.commitment(ROOT)
        cls.train = cls.packet["train"]

    def test_reference(self):
        self.assertEqual(sum(engine.WEIGHTS.values()), 100)
        self.assertEqual(len(engine.WEIGHTS), 10)
        self.assertEqual(self.packet["rules"], engine.CONTRACT)
        self.assertEqual(self.packet["weights"], engine.WEIGHTS)
        dev = engine.validation(self.train)
        rows = engine.scores(self.packet, dev, self.base)
        loss = engine.losses(rows)
        self.assertNotIn("polymerase", loss)
        self.assertEqual(engine.points(loss, loss, loss)[0], 50.0)
        self.assertEqual(
            rows, engine.scores(self.packet, dev, self.base, isolated=True)
        )
        self.assertEqual(
            rows, engine.scores(self.packet, dev, self.base, method="persistence")
        )

    def test_log_score_and_link_penalty(self):
        ref = dict.fromkeys(engine.WEIGHTS, 0)
        loss = ref | {"body": math.log(2)}
        total, parts = engine.points(loss, ref, ref)
        self.assertEqual(parts["body"], 20)
        self.assertEqual(total, 47)
        self.assertEqual(engine.points(loss, ref, loss)[1]["body"], 33.333333)
        self.assertEqual(
            engine.points(loss, ref, ref | {"body": 99}), engine.points(loss, ref)
        )
        self.assertEqual(engine.points(ref | {"longitudinal": 10000}, ref)[0], 42.5)

    def test_weighting(self):
        # Two different study sizes, two different arm sizes, equal study weight.
        rows = [("x", "A", "arm1", 0, 1, v) for v in (0, 4)]
        rows += [("x", "A", "arm2", 0, 1, 8), ("x", "B", "arm3", 0, 1, 15)]
        self.assertEqual(engine.losses(rows), {"x": 10})

    def test_reference_sd_is_unranked(self):
        dev = engine.validation(self.train)
        dev["crypt"] = self.train["crypt"]
        ref = engine.losses(engine.scores(self.packet, dev, self.base))
        model = copy.deepcopy(self.base)
        model["sigma"]["crypt"][0] *= 2
        result, details = trial.estimate(self.packet, dev, model, ref)
        self.assertEqual(set(details["telomere_loss"]), {"blood", "cell", "crypt"})
        self.assertAlmostEqual(
            sum(details["telomere_loss"].values()) / 3,
            details["full"]["telomere"]["loss"],
            places=8,
        )
        for source, pred in zip(
            self.train["crypt"], details["crypt_forecasts"], strict=True
        ):
            self.assertEqual(pred, {k: source[k] for k in engine.CRYPT})
        self.assertLess(result["score"], 50)
        self.assertEqual(details["reference_sd"]["score"], 50)
        self.assertEqual(details["reference_sd"]["parts"]["polymerase"], 50)
        self.assertEqual(model["sigma"]["crypt"][0], 2 * engine.SCALE["crypt"][0])

    def test_program_contract(self):
        for value in (0, -1, True, 1e20, float("nan")):
            bad = copy.deepcopy(self.base)
            bad["sigma"]["cell"][0] = value
            with self.assertRaises(ValueError):
                engine.check(bad, self.base)
        for change in (
            {"packet_id": "bad"},
            {"hypothesis": " "},
            {"other": 5},
            {"muscle": {}},
            {"cohorts": {"ipop": False}},
        ):
            with self.assertRaises(ValueError):
                engine.check(self.base | change, self.base)
        for raw in ('{"a":1,"a":2}', "[Infinity]", '{"a":1e1000}'):
            with self.assertRaises(ValueError):
                engine.strict(raw)

    def test_state_updates(self):
        r = self.train["cells"]["series"][0]
        eq = self.base["cell"] | {"growth": "growth+d_growth", "sen": "growth"}
        a, b = list(engine.cell_path(eq, r, 2))
        self.assertAlmostEqual(a[2], r["visits"][-1][1])
        self.assertAlmostEqual(b[2], a[1])
        self.assertAlmostEqual(b[1] - a[1], a[1] - r["visits"][-1][1])
        c = self.train["crypt"][0]
        f = engine.crypt_path(self.base["crypt"], c, 70)
        self.assertAlmostEqual(f["sbs"], c["sbs"] * 70 / c["age"])
        with self.assertRaises(ValueError):
            engine.crypt_path(self.base["crypt"] | {"content": -1000}, c, 70)
        with self.assertRaises(ValueError):
            list(engine.muscle_path({"ds": 1, "df": 0}, self.train["muscle"][0]))

    def test_masks_and_bounds(self):
        dev = engine.validation(self.train)
        err = engine.losses(engine.scores(self.packet, dev, self.base))
        program = copy.deepcopy(self.base)
        program["cohorts"]["ipop"]["a"][0][1] = 0.5
        other = engine.losses(engine.scores(self.packet, dev, program))
        self.assertNotEqual(other["coupling"], err["coupling"])
        self.assertEqual(
            err, engine.losses(engine.scores(self.packet, dev, program, isolated=True))
        )
        program["cohorts"]["ipop"]["a"][0][1] = 3.1
        with self.assertRaises(ValueError):
            engine.check(program, self.base)

    def test_rank_and_omission(self):
        rows = [
            {
                "slug": name,
                "name": name,
                "score": s,
                "parts": dict.fromkeys(engine.WEIGHTS, s) if s is not None else None,
            }
            for name, s in [("Z", 13), ("A", 13), ("X", 0), ("B", None)]
        ]
        trial.rank(rows)
        self.assertEqual([r["rank"] for r in rows], [1, 1, 3, None])
        self.assertEqual([r["slug"] for r in rows], ["A", "Z", "X", "B"])
        self.assertEqual(len(trial.omit(rows)), 10)
        self.assertEqual([r["rank"] for r in trial.omit(rows)["body"]], [1, 1, 3])

    def test_seed_and_inventory(self):
        self.assertEqual(
            trial.draw_seed({"b": None, "a": "y"}),
            trial.draw_seed({"a": "y", "b": None}),
        )
        self.assertNotEqual(trial.draw_seed({"a": "x"}), trial.draw_seed({"a": "y"}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "submissions"
            folder.mkdir()
            slug = next(iter(self.lock["roster"]))
            path = folder / (slug + ".json")
            shutil.copyfile(ROOT / "starter.json", path)
            files = dict.fromkeys(self.lock["roster"])
            files[slug] = self.lock["starter"]
            obj = {
                "date": "2026-12-22",
                "files": files,
                "notes": dict.fromkeys(files, "test"),
            }
            (root / "manifest.json").write_text(json.dumps(obj))
            self.assertEqual(trial.inventory(root, self.lock), obj)
            extra = folder / "extra"
            extra.touch()
            with self.assertRaises(ValueError):
                trial.inventory(root, self.lock)
            extra.unlink()
            path.write_text("{}")
            with self.assertRaises(ValueError):
                trial.inventory(root, self.lock)
            path.unlink()
            path.symlink_to(ROOT / "starter.json")
            with self.assertRaises(ValueError):
                trial.inventory(root, self.lock)

    def test_archive_rejects_rewritten_manifest_or_draw(self):
        for name in ("manifest", "body"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "trial"
                shutil.copytree(ROOT, root)
                path = root / (name + ".json")
                obj = trial.read(path)
                if name == "manifest":
                    obj["notes"]["astra"] = "Changed after grading"
                else:
                    obj["cases"][0]["visits"][-1][0][0] += 0.001
                path.write_bytes(trial.serialized(obj))
                with self.assertRaisesRegex(ValueError, "Invalid digest"):
                    trial.replay(root)
