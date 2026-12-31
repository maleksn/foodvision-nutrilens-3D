# Rice experiment with four depth orientations and rim fitting

Run `wsl.exe -d Ubuntu-24.04 -- bash rice_fusion_wsl.sh` from the project root on the original workstation. Requires the existing segmentation and cached model from the geometry diagnosis. Measurements are saved before scoring. The production API was unchanged.

The input photo, rice mask, detected circle, 20 cm diameter, 23 mm equivalent focal length and 0.67 g/cm³ bulk density were held fixed. Depth Anything V2 Metric Indoor Large was run on 0°, 90°, 180° and 270° rotations. Each depth map was rotated back and calibrated independently using the original scale method. Fusion averages the four calibrated depths at each pixel with equal weights before any cavity or volume estimate. The rim variant changes the plane fit from 88–103% to 98–99.5% of the detected radius, excludes food and retains the 4 mm tolerance. Circle detection itself is unchanged.

| Variant | Estimated depth cm | Volume cm³ | Mass g | Error vs 140 g | Below floor |
|---|---:|---:|---:|---:|---:|
| Original | 1.154 | 63.5 | 42.5 | 69.64% | 17.57% |
| Narrow rim | 1.330 | 67.3 | 45.1 | 67.79% | 16.03% |
| Four maps | 1.754 | 97.2 | 65.1 | 53.50% | 7.66% |
| Both | 2.076 | 105.0 | 70.4 | 49.71% | 6.13% |

Both changes reduced absolute error by 27.9 g (28.62% relative reduction). The combined run assigned all 105.0 cm³ to the modeled cavity. Its inferred depth has no independent validation. Single-orientation controls reproduced 42.5, 75.9, 60.1 and 81.6 g respectively. No orientation was selected using the reference. This is one photo, not a general performance estimate.

[Measurements](measurements.json) · [Scores](scores.json)
