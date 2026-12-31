"""Analytical fixtures independent of the photographed serving."""
import unittest
from unittest.mock import patch
import numpy as np
from container_calibrator import compute_container_scale, STANDARD_CONTAINERS
from volume_integrator import (estimate_cavity, calculate_volumetric_weight,
                               fit_global_container_plane)


class PlateTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[-120:121, -120:121]
        self.r = np.hypot(self.x, self.y) / 100
        self.mask = self.r < .65
        self.circle = (120, 120, 100)
        self.box = np.array([20, 20, 220, 220])
        self.plane = (np.array([0., 0., 1.]), -.5)
        self.info = dict(plane_source="rim_annulus", rim_center_3d=np.array([0., 0., .5]))

    def cloud(self, z):
        return np.stack([self.x * z / 500, self.y * z / 500,
                         np.broadcast_to(z, self.x.shape)], axis=-1)

    def scale(self, z, override=None):
        return compute_container_scale(self.box, self.cloud(z), plate_circle=self.circle,
                                       fx=500, fy=500, cx=120, cy=120, diameter_cm=override)

    def test_default_and_override(self):
        self.assertTrue(all("cavity_depth_cm" not in s for s in STANDARD_CONTAINERS.values()))
        self.assertAlmostEqual(self.scale(.5)[0], 1.)
        self.assertAlmostEqual(self.scale(.5, 24)[0], 1.2)
        with self.assertRaises(ValueError):
            self.scale(.5, -1)

    def test_invalid_calibration(self):
        for z in [.15, 4.]:
            self.assertEqual(self.scale(z)[1]["status"], "scale_out_of_range")

    def test_recover_surface(self):
        for depth in [.4, 1.5, 2.]:
            z = .5 + depth/100 * np.maximum(1-self.r**4, 0)
            z[self.mask] = .47
            h, source, _ = estimate_cavity(self.cloud(z), [self.mask], self.plane, self.info, 10)
            self.assertEqual(source, "exposed_plate_fit")
            self.assertAlmostEqual(h, depth, delta=.2)

    def test_plane_calibrated_from_visible_rim(self):
        z = np.full(self.r.shape, .5)
        z[self.mask] = .48
        cloud = self.cloud(z)
        plane, info = fit_global_container_plane(self.box, cloud, [self.mask], self.circle, True)
        self.assertEqual(info["plane_source"], "rim_annulus")
        self.assertAlmostEqual(plane[1], -.5)
        self.assertIsNone(estimate_cavity(cloud, [self.mask], plane, info, 10)[0])

    @patch("volume_integrator.calculate_macros", return_value={})
    def test_analytical_volume(self, _):
        mask = self.r <= 1.
        result = calculate_volumetric_weight(
            mask, np.full(self.r.shape, .48), 500, 500, 120, 120,
            "rice", self.plane, 1.2, 10., self.info["rim_center_3d"], "rim_annulus")
        self.assertAlmostEqual(result["volume_above_cm3"],
                               mask.sum()*(50**3-48**3)/(3*500**2), delta=.1)
        self.assertAlmostEqual(result["cavity_volume_cm3"], .7*1.2*np.pi*100, delta=.1)

    def test_no_evidence(self):
        self.assertIsNone(estimate_cavity(self.cloud(.5), [self.r < .9],
                                         self.plane, self.info, 10)[0])

    @patch("volume_integrator.calculate_macros", return_value={})
    def test_rim_continuity(self, _):
        plane, info = fit_global_container_plane(self.box, self.cloud(.5),
                                                [self.mask], self.circle, True)
        def mass(z, density=.67):
            return calculate_volumetric_weight(
                self.mask, np.full(self.r.shape, z), 500, 500, 120, 120,
                "rice", plane, 1., 10., info["rim_center_3d"], info["plane_source"],
                density)["weight_g_raw"]
        below, flush, above = [mass(z) for z in (.501, .5, .499)]
        self.assertTrue(0 < below < flush < above)
        self.assertLess(above-below, 20)
        self.assertAlmostEqual(mass(.5, 1.34), 2*flush)
        self.assertEqual(mass(.52), 0.)

if __name__ == "__main__":
    unittest.main()
