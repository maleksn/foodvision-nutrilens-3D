# Empty plate experiment

From the project root on the original workstation, run `wsl.exe -d Ubuntu-24.04 -- bash plate_pair_wsl.sh --diameter 18`. This experiment defaults to the measured 18 cm rim span. The main application remains unchanged. The earlier provisional 20 cm run is archived separately and excluded from evaluation.

The full and empty photographs were processed independently using Depth Anything V2 Metric Indoor Large with four equally weighted rotations and independent scale calibration. Geometry uses the 960 × 1280 grid. The same rice recipe, Grounding DINO and SAM 2.1 supply the full-image mask. The JPEG files contain no focal-length tag, so 23 mm equivalent is assumed. Rice bulk density is held at 0.67 g/cm³. No dish depth or scale readings enter inference.

Rim outlines establish the centers and relative scale. SIFT features on the dishes give a 42.55° rotation with 220 inliers. The outline IoU after registration is 0.993. This tests image alignment only. The median absolute disagreement over exposed inner dish areas is 1.73 mm. Both depth maps are referenced to their own fitted rim planes.

| Method | Volume cm³ | Mass g | Absolute error % |
|---|---:|---:|---:|
| Full photo only, estimated dish profile | 118.5 | 79.4 | 55.89 |
| Depth from empty photo with the same assumed radial profile | 226.0 | 151.4 | 15.89 |
| Registered empty surface under the food mask | 213.8 | 143.2 | 20.44 |

The scale reference is 446 − 266 = 180 g. Scoring uses saved estimates rounded to 0.1 g. The registered comparison sums positive filled thickness beneath the rim over the projected footprint and adds any above-rim frustum volume. All three estimates have zero modeled volume above the rim. Central depth estimates from the full and empty plates were 2.29 and 3.24 cm respectively. Actual depth and density are unverified. This is one serving. Do not select a deployment method on this observation alone.

[Measurements](measurements.json) · [Scores](scores.json)
