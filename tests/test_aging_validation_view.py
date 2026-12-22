"""Offline validation report and safe data embedding."""

import json
import unittest

from biotwinbench.simulators import (
    aging,
    aging_markers,
    aging_organs,
    aging_validation_view,
)


class AgingValidationViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = aging.simulate()
        cls.organs = aging_organs.compare(run)
        cls.markers = aging_markers.compare(run)

    def test_preserves_profile_and_permutation_data(self):
        html = aging_validation_view.render(
            {
                "organs": self.organs,
                "markers": self.markers,
                "other": "unused_extra_data",
            }
        )
        payload = html.split('<script id="data" type="application/json">', 1)[1]
        data = json.loads(payload.split("</script>", 1)[0])
        self.assertEqual(data["profiles"], self.organs["profiles"])
        self.assertEqual(data["markers"], self.markers["markers"])
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("unused_extra_data", html)

    def test_source_is_text(self):
        name = "</script><script>unexpected()</script>"
        markers = {
            **self.markers,
            "source": {**self.markers["source"], "citation": name},
        }
        html = aging_validation_view.render({"organs": self.organs, "markers": markers})
        self.assertNotIn(name, html)
