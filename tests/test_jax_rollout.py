"""Optional accelerator checks. The reference grader does not require JAX."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


if not find_spec("jax"):
    raise unittest.SkipTest("JAX is optional")

import numpy as np

from colab import discovery_compute as base
from colab import jax_rollout


class JaxRolloutTests(unittest.TestCase):
    config = base.Config(population=27, chunk_size=8, rollouts=3, steps=24, seed=171)

    def _compare(self, solver):
        noise = np.random.default_rng(19).standard_normal((9, 4, 10), dtype=np.float32)
        # Stress the projection at the state boundaries and in mixed-sign states.
        noise[0, 1:, ::2] = 19.
        noise[1, 1:, 1::2] = -20.
        expected = base.simulate_chunk(noise, self.config, base.Backend("numpy"))
        actual = jax_rollout.simulate_chunk(noise, self.config, solver=solver)
        self.assertEqual(actual.keys(), expected.keys())
        for name in expected:
            with self.subTest(metric=name):
                self.assertEqual(actual[name].shape, expected[name].shape)
                if name == "worse_rollouts":
                    np.testing.assert_array_equal(actual[name], expected[name])
                else:
                    np.testing.assert_allclose(actual[name], expected[name], rtol=2e-5, atol=5e-7)
        neutral = jax_rollout.simulate_chunk(noise, replace(self.config, intensity=0),
                                             solver=solver)
        for name in ("delta", "organ_delta", "worse_rollouts", "rollout_sd"):
            np.testing.assert_array_equal(neutral[name], 0.)

    def test_pure_jax_step_projection(self):
        self._compare("jax")

    @unittest.skipUnless(find_spec("diffrax"), "Diffrax is optional")
    def test_diffrax_step_projection(self):
        self._compare("diffrax")

    def test_streaming_and_resume(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.json"
            partial = jax_rollout.run(self.config, checkpoint=path, solver="jax", max_chunks=2)
            self.assertFalse(partial["complete"])
            self.assertEqual(partial["members"], 16)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                jax_rollout.run(replace(self.config, seed=5), checkpoint=path, solver="jax")
            resumed = jax_rollout.run(self.config, checkpoint=path, solver="jax")
            self.assertEqual(resumed, jax_rollout.run(self.config, solver="jax"))
            self.assertTrue(resumed["complete"])
            self.assertEqual(resumed["members"], self.config.population)
            expected = base.run(self.config, backend="numpy")
            for key in ("delta_mean", "candidate_mean", "control_mean", "delta_mc_se"):
                self.assertAlmostEqual(resumed[key], expected[key], places=6)

    def test_argument_guards(self):
        for bad in (np.zeros((3, 1, 10)), np.zeros((0, 4, 10)), np.full((1, 4, 10), np.nan)):
            with self.assertRaisesRegex(ValueError, "noise"):
                jax_rollout.simulate_chunk(bad, self.config, solver="jax")
        with self.assertRaisesRegex(ValueError, "solver"):
            jax_rollout.run(self.config, solver="invalid")
        with self.assertRaisesRegex(ValueError, "max_chunks"):
            jax_rollout.run(self.config, solver="jax", max_chunks=True)
