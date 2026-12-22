"""Offline RNA readout contract with synthetic group means."""

import json
import unittest

from biotwinbench.simulators.aging_rna_view import render


def fixture():
    def tissue(name, delta):
        return {
            "tissue": name,
            "fit_n": [7, 12, 16, 11],
            "test_n": [9, 10, 15, 8],
            "observed": [0, -0.052, 0.22, delta],
            "predictions": {
                "coupled": [0, 0.10, 0.23, 0.4],
                "shared": [0, 0.15, 0.31, 0.63],
                "linear": [0, 0.15, 0.25, 0.35],
                "flat": [0, 0, 0, 0],
                "age_mean": [0, 0.24, 0.31, 0.51],
                "training": [0, 0.23, 0.25, 0.55],
            },
        }

    def gene(delta):
        return {
            "mae": {
                "coupled": 0.11,
                "shared": 0.13,
                "linear": 0.09,
                "flat": 0.21,
                "age_mean": 0.12,
                "training": 0.17,
            },
            "tissues": {
                "pulmonary": tissue("Lung", delta),
                "digestive": tissue("Colon - Transverse", 0.31),
            },
        }

    return {
        "bands": ["20–39", "40–49", "50–59", "60–69"],
        "genes": {"CDKN2A": gene(0.53), "CDKN1A": gene(-0.04)},
    }


def embedded(html):
    script = html.split('<script id="data" type="application/json">', 1)[1]
    return json.loads(script.split("</script>", 1)[0])


class AgingRnaViewTest(unittest.TestCase):
    def test_only_group_contrasts_counts_and_errors(self):
        report = fixture()
        report["metadata"] = "unused metadata"
        gene = report["genes"]["CDKN2A"]
        gene["extra"] = "unused gene data"
        gene["tissues"]["pulmonary"]["donors"] = ["unused donor data"]
        html = render(report)
        self.assertEqual(embedded(html), fixture())
        self.assertNotIn("unused", html)
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("script src=", html)
        self.assertIn("Mean absolute error", html)

    def test_reverse_errors_and_independent_staining(self):
        report = fixture()
        report["donors"] = {"fit": 100, "test": 90, "rows": ["unused donor"]}
        gene = report["genes"]["CDKN2A"]
        gene["reverse_mae"] = {**gene["mae"], "coupled": 0.24}
        ordering = {
            "coupled": {"pairs": 3, "concordant": 0},
            "shared": {"pairs": 3, "concordant": 3},
            "linear": {"pairs": 3, "concordant": 1},
            "training": {"pairs": 3, "concordant": 2},
        }
        report["independent_staining"] = {
            "source": "Study </script><script>unexpected()</script>",
            "ordering": ordering,
            "rows": "unused staining data",
        }
        html = render(report)
        data = embedded(html)
        self.assertNotIn("unused", html)
        self.assertNotIn("Study </script>", html)
        self.assertEqual(data["donors"], {"fit": 100, "test": 90})
        self.assertEqual(data["genes"]["CDKN2A"]["reverse_mae"], gene["reverse_mae"])
        self.assertEqual(data["independent_staining"]["ordering"], ordering)

    def test_tissue_checks_without_reverse_split(self):
        report = fixture()
        report["excluded"] = {"renal": "Kidney - Cortex"}
        gene = report["genes"]["CDKN2A"]
        counts = {
            "coupled": {"pairs": 1, "concordant": 1, "ties": 0},
            "linear": {"pairs": 1, "concordant": 0, "ties": 1},
            "shared": {"pairs": 1, "concordant": 0, "ties": 0},
        }
        gene["ordering"] = {"40–49": {**counts, "other": "unused"}}
        gene["omit_one_mae"] = {"pulmonary": {"coupled": 0.25, "other": "unused"}}
        data = embedded(render(report))
        self.assertEqual(data["excluded"], report["excluded"])
        result = data["genes"]["CDKN2A"]
        self.assertNotIn("reverse_mae", result)
        self.assertEqual(result["ordering"], {"40–49": counts})
        self.assertEqual(result["omit_one_mae"], {"pulmonary": {"coupled": 0.25}})

    def test_inert_labels(self):
        report = fixture()
        name = "</script><script>unexpected()</script>"
        report["genes"][name] = report["genes"].pop("CDKN2A")
        report["genes"][name]["tissues"]["pulmonary"]["tissue"] = name
        html = render(report)
        self.assertNotIn(name, html)
        self.assertEqual(embedded(html), report)

    def test_missing_groups_and_misaligned_values(self):
        report = fixture()
        tissues = report["genes"]["CDKN1A"]["tissues"]
        tissues["pulmonary"]["predictions"]["linear"].pop()
        with self.assertRaisesRegex(ValueError, "age band"):
            render(report)
        tissues.clear()
        with self.assertRaisesRegex(ValueError, "tissue"):
            render(report)
        report["genes"].clear()
        with self.assertRaisesRegex(ValueError, "gene"):
            render(report)

    def test_nonfinite_values(self):
        report = fixture()
        report["genes"]["CDKN1A"]["mae"]["linear"] = float("nan")
        with self.assertRaises(ValueError):
            render(report)
