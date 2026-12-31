"""API regression checks with real photos and the installed checkpoints."""
import os
os.environ['NUTRILENS_OFFLINE'] = '1'
import json
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from main import app
from usda_client import get_food_density


class RiceAPI(unittest.TestCase):
    client = TestClient(app)
    url = "/analyze-image"
    photo = Path("full_plate.jpg").read_bytes()
    reference = Path("empty_plate.jpg").read_bytes()
    fields = dict(ingredients=json.dumps(json.loads(Path("recipe.rice.json").read_text())["ingredients"]),
                  diameter_cm="18", focal_length_35mm="23")

    def test_density(self):
        for label in ["rice", "yellow rice", "white rice", "cooked rice"]:
            self.assertEqual(get_food_density(label), .715)
        self.assertEqual(get_food_density("brown rice"), .82)

    def test_invalid_reference(self):
        resp = self.client.post(self.url, files={"file": self.photo, "empty_plate": b"not a photo"})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["status"], "invalid_empty_plate")

    def test_reference_mode(self):
        resp = self.client.post(self.url, data=self.fields,
                                files={"file": self.photo, "empty_plate": self.reference})
        self.assertEqual(resp.status_code, 200)
        r = resp.json()
        self.assertEqual(r["status"], "success")
        self.assertEqual(r["calibration"]["cavity_source"], "empty_plate")
        self.assertAlmostEqual(r["calibration"]["cavity_depth_cm"], 3.2446, delta=.01)
        self.assertEqual(r["items"][0]["density_g_cm3"], .715)
        self.assertAlmostEqual(r["total_meal"]["weight_g"], 161.6, delta=.5)
        self.assertTrue(r["annotated_image_base64"])
        print("HTTP reference estimate",r["total_meal"]["weight_g"])

    def test_legacy(self):
        resp = self.client.post(self.url, data=dict(self.fields,diameter_cm="20",bulk_density_g_cm3=".67"),
                                files={"file": Path("assets/step1_input_rice.jpg").read_bytes()})
        r = resp.json()
        self.assertEqual(r["status"], "inconsistent_geometry")
        self.assertEqual(r["calibration"]["method"], "single_image_metric3d")
        self.assertEqual(r["items"][0]["density_g_cm3"], .67)
        self.assertAlmostEqual(r["total_meal"]["weight_g"], 6.2, delta=.5)
