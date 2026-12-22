"""Inverse-panel replay, physical checks and independent small-instance solvers."""

import json
import math
import unittest
from collections import defaultdict
from itertools import product

from biotwinbench.challenge import development as dev


class TestDevelopmentChallenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = dev.cases(7)

    def test_public_identifiability(self):
        self.assertEqual([c.id for c in self.panel], [f"ont_x{i}" for i in range(1, 9)])
        self.assertEqual(self.panel, dev.cases(7))
        for c, other in zip(self.panel, dev.cases(8), strict=True):
            with self.subTest(c.id):
                self.assertNotEqual(c.observations, other.observations)
                self.assertEqual({k: type(v) for k, v in c.values.items()},
                                 {k: type(v) for k, v in other.values.items()})
                self.assertEqual(c.tolerances.keys(), c.values.keys())
                self.assertEqual(c.shortcut.keys(), c.values.keys())
                self.assertEqual(c.values, c.recovered)
                self.assertTrue(any(abs(v - c.shortcut[k]) > c.tolerances[k] for k, v in c.values.items()))
                public = json.loads(json.dumps(c.observations, sort_keys=True, allow_nan=False))
                self.assertEqual(dev.recover(c.id, public), c.values)
                # Inversion must reject a corrupted channel, even with all parameters restricted to truth.
                public["levels"] = {k: [c.values[k]] for k in public["levels"]}
                y = public["rows"][-1]["y"]
                y[next(iter(y))] += 1e3
                with self.assertRaises(ValueError):
                    dev.recover(c.id, public)

    def test_no_relay_total(self):
        # With zero relay the Laplacian cancels from the total A recurrence.
        result = dev._strip((.23, 0, .45), [.61, .53, 6, 22])
        early = .61 / .45 * (1 - (1 - .45 / 4) ** 6)
        late = .53 / .45 + (early - .53 / .45) * (1 - .45 / 4) ** 16
        self.assertAlmostEqual(result["total"], late)
        self.assertEqual(result["has_relay"], 0)

    def test_closure_reflection_and_bifurcation(self):
        probe = [1, .002, 90, .882]
        stiff = dev._folds((1.53, 4.11, 2.22), probe)
        soft = dev._folds((1.53, 3.38, 2.22), [1, .002, 90, .891])
        self.assertEqual(stiff["open_count"], 8)
        self.assertEqual(soft["open_count"], 0)
        mirror = dev._folds((2.22, 4.11, 1.53), [10, *probe[1:]])
        for k in ("exposure", "gap", "contact_time"):
            self.assertAlmostEqual(stiff[k], mirror[k])
        self.assertAlmostEqual(stiff["moment"] + mirror["moment"], 11 * stiff["gap"])

    def test_masked_phase_and_reciprocal(self):
        p = (.14, .49, .57, 5)
        outputs = [dev._inheritance(p, [.53, .71, .67, -1, i]) for i in range(3)]
        self.assertEqual(outputs[0], outputs[2])
        self.assertAlmostEqual(outputs[0]["contrast"], -outputs[1]["contrast"])
        self.assertAlmostEqual(outputs[0]["mass"], outputs[1]["opposite_mass"])
        self.assertAlmostEqual(outputs[0]["m_mark"], (1 - (1 - .53 * .82**5) * .86**4) * (.94 * .92)**5)

    def test_joint_moments_and_contact_conservation(self):
        x = list(range(1, 11))
        p = (76, .65, .16)
        full = dev._founders(p, x)
        for k, v in dev._founders(p, x, moments_only=True).items():
            self.assertAlmostEqual(full[k], v)
        self.assertGreater(full["covariance"], 0)
        self.assertAlmostEqual(dev._founders(p, x, shortcut=True)["covariance"], 0)
        q = dev._contacts((2, 3, .32), [.8, 2, 1, 1])
        self.assertAlmostEqual(q["committed"], 7 * .22 * .1**2 / (.1**2 + .45**2))
        self.assertAlmostEqual(q["other"], 7 * .12 * .9)
        self.assertAlmostEqual(q["uncommitted"] + q["committed"] + q["other"], 7)

    def test_two_type_branching_by_explicit_histories(self):
        # Three generations suffice to exercise both the delayed state and the >=8 tail.
        law = {(1, 0, 0): 1.}
        for u in (.2, .8, .4):
            end, pause, resume = .11 + .13 * u, .23 * (1 - .55 * u), .49 - .21 * u
            cycling = [(0, 0, 1, end), (0, 1, 0, pause), (2, 0, 0, 1 - end - pause)]
            delayed = [(1, 0, 0, resume), (0, 1, 0, 1 - resume)]
            next_law = defaultdict(float)
            for (c, d, t), probability in law.items():
                for births in product(*([cycling] * c + [delayed] * d)):
                    state = tuple(sum(tip[i] for tip in births) + (t if i == 2 else 0) for i in range(3))
                    next_law[state] += probability * math.prod(tip[3] for tip in births)
            law = next_law
        result = dev._branch((.11, .23, .49), [.2, 1, .8, 1, .4, 1])
        for i, name in enumerate(("cycling", "delayed", "terminal")):
            self.assertAlmostEqual(result[name], sum(state[i] * p for state, p in law.items()))
        for k, name in ((0, "extinct"), (1, "singleton"), (8, "upper_tail")):
            self.assertAlmostEqual(result[name], sum(p for (c, d, _), p in law.items() if c + d == k))

    def test_transfer_and_censored_delay(self):
        y = dev._flux((.29, .08, .67), [.67, .8, 9, 6, 18])
        self.assertAlmostEqual(sum(y[k] for k in ("available", "reserve", "structural", "spent")),
                               94 + y["supplied"])
        p = (.17, 7, .15, .49)
        x = [.28, .85, 70, 20]
        result = dev._delay(p, x)
        # Compute the completion CDF by shifting the cumulative onset law.
        expected = sum(w * (1 - dev._delay(p, [*x[:3], 20 - i])["onset_free"])
                       for i, w in enumerate((.15, .49, .36), start=1))
        self.assertAlmostEqual(result["delivered"], expected)
        self.assertAlmostEqual(expected + result["pending"] + result["onset_free"], 1)
        self.assertGreater(result["pending"], 0)


if __name__ == "__main__":
    unittest.main()
