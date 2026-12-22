"""Check the anonymous ring using plain small-state probability enumeration."""

import json
import math
import unittest
from collections import defaultdict
from itertools import product

from biotwinbench.challenge import pol_blind as pol
from biotwinbench.challenge.rounds import check, encode, task_for


def _brute(p, starts, turns, band, discount):
    states = {(tuple(starts), 0, False): 1.}
    for tick, step in enumerate(turns, start=1):
        nxt = defaultdict(float)
        for (pos, winding, odd), prob in states.items():
            for flags in product((0, 1), repeat=len(pos)):
                locations = [i + step*m for i, m in zip(pos, flags)]
                sites = tuple(sorted(j % len(p) for j in locations))
                if len(set(sites)) < len(sites):
                    continue
                wrap = sum(j // len(p) for j in locations)
                chance = math.prod(p[i] if flag else 1 - p[i] for i, flag in zip(pos, flags))
                parity = len(set(sites) & set(band)) % 2 if tick == len(turns)//2 else odd
                nxt[sites, (winding+wrap) % 3, parity] += prob * chance
        states = nxt
    mass = math.fsum(states.values())
    score = odd_total = wind = joint = 0
    for (pos, w, odd), prob in states.items():
        power = sum(j-i for i, j in zip(pos[::2], pos[1::2]))
        value = discount**power
        score += value * prob
        odd_total += odd * prob
        wind += (w == 1) * prob
        joint += odd * (w == 1) * value * prob
    return dict(log_free=math.log(mass), span=score/mass, odd=odd_total/mass,
                winding=wind/mass, joint=joint/mass)


class BlindRingTests(unittest.TestCase):
    def test_brute_force(self):
        p = [.68, .28, .47, .44, .51, .26, .36]
        for turns in ([1]*5, [-1]*6, [1, -1, -1, 1, 1]):
            args = (p, [0, 1, 4, 6], turns, [1, 2, 5], .92)
            expected = _brute(*args)
            for replay in (False, True):
                outputs = pol._forecast(*args, replay=replay)
                for k, v in expected.items():
                    self.assertAlmostEqual(outputs[k], v, places=11)

    def test_anonymous_reconstruction(self):
        data = pol.cases(81)[0].observations
        p = pol._recover(data)
        self.assertEqual(p.index(max(p)), 0)
        self.assertGreater(p[1], p[-1])
        rotated = p[17:] + p[:17]
        for values in (rotated, rotated[::-1]):
            new = pol._measure(values)
            new["triples"].reverse()
            again = pol._recover({"sites": len(p), **new})
            for original, recovered in zip(p, again, strict=True):
                self.assertAlmostEqual(original, recovered, delta=1e-7)
        with self.assertRaises(ValueError):
            pol._recover({"sites": 41, **pol._measure([.4] * 41)})

    def test_replay(self):
        for seed in (0, 1271, 2**127):
            case, = pol.cases(seed)
            public = json.loads(encode(case.observations))
            self.assertEqual(case.id, "pol_b1")
            results = check(case, task_for("polfidelitybench", case))
            self.assertTrue(results.pop("oracle"))
            self.assertEqual(len(results), 9)
            self.assertFalse(any(results.values()))
            public.pop("short")
            answer = pol.solve(public)
            for k, value in case.values.items():
                self.assertAlmostEqual(answer[k], value, delta=case.tolerances[k] / 100)
            self.assertLessEqual(answer["joint"], min(answer[k] for k in ("odd", "winding", "span")))
