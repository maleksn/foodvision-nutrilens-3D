# Rice mass error investigation

Run `wsl.exe -d Ubuntu-24.04 -- bash diagnose_wsl.sh` from the project root on the original workstation. Intermediate calibrated depth arrays are cached under ~/nutri-run/diagnosis. The production API and the original comparison are unchanged. Capture checks the same estimates and calibration against the saved comparison when analyzed.

## What the controls isolate

A synthetic 20 cm circular dish with a 1.5 cm well, a 6 cm food radius and a parabolic cap rising 1.8 cm above the rim has an analytical volume of 266.74 cm³. This matched-profile fixture tests the arithmetic under the assumed shape only.

| Geometry supplied | Volume in cm³ | Error |
|---|---:|---:|
| Perfect reference plane and exact metric depth | 266.7 | −0.02% |
| Exact depth, automatic calibration and plane | 247.6 | −7.18% |
| All depths multiplied by 5 before calibration | 247.6 | −7.18% |
| Constant 84 cm added before calibration | 47.2 | −82.30% |
| Exact metric depth, plane fitted at 98–99.5% of radius | 265.1 | −0.62% |

The additive offset is an illustrative stress test, not a measured offset in the photograph. A single scale factor cannot generally correct offsets or local shape errors. The production annulus includes sloping dish and potentially background. The narrow-band check refits only the plane and cavity, keeping the input metric scale fixed.

## Actual photograph

| Model | Original g | Ray intersection with modeled floor g | Narrow rim fit g |
|---|---:|---:|---:|
| Metric3D | 6.2 (rejected) | 6.47 | 8.6 |
| Depth Anything V2 | 42.5 | 44.57 | 45.1 |
| MoGe-2 | 33.0 | 33.56 | 33.0 |

These are separate sensitivity tests. The ray test solves for the first modeled floor intersection with each food ray and sums positive frustum volumes. It retains the original assumed floor profile. The mask covers 99.69% of the central disk of radius 0.5 times the detected radius. The central floor is extrapolated. The plotted section uses a local median in an 11 by 5 pixel window. The dashed line is the fitted rim. The modeled floor is evaluated at the rim-plane projection used by the production integral.

![Cross sections](section.svg)

## Depth Anything V2 orientation check

RGB rotations of 0°, 90°, 180° and 270° counterclockwise produced 42.5, 75.9, 60.1 and 81.6 g respectively. Predictions were rotated back to source coordinates before applying the same segmentation and geometry. All four scale checks passed. This measures sensitivity to orientation including model preprocessing. These are repeated transformations of one image. No rotation was selected to improve the score.

The 140 g reference was reserved for interpretation. At the assumed 0.67 g/cm³ and 125.5 cm² projected area it implies an effective thickness of 1.67 cm, compared with 0.51 cm reconstructed by Depth Anything V2. Independent dish-profile, bulk-density and height measurements are needed to attribute the remaining error.

[Diagnostics](diagnostics.json) · [Rotation results](rotation.json)
