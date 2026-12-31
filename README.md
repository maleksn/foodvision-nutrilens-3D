# NutriLens 3D — portion mass from a known food and an empty plate

The primary demonstration uses one overhead photograph of the food and one of the same empty circular plate. Grounding DINO and SAM 2.1 locate and segment the food. Depth Anything V2 Metric Indoor Large estimates geometry from both photographs. Only the empty plate supplies the central dish depth. The API accepts neither a measured depth nor a reference weight.

**Development example** — 18 cm rim diameter, 23 mm equivalent focal length, automatically fitted depth 3.2446 cm, volume 226.01 mL and assumed rice bulk density 0.715 g/mL. The estimate was **161.6 g** against 180 g on the scale, an absolute percentage error of **10.22%**. This is a single development case. See [experiment history](#experiment-history) for failures and sensitivity to the assumed profile.

[Food photograph](full_plate.jpg) · [Empty plate](empty_plate.jpg) · [API output](results/plate_pair/primary/result.json) · [Annotated photo](results/plate_pair/primary/output.jpg)

## Open the local studio

**On the prepared Windows demonstration computer**, double-click **Start NutriLens.cmd** in this folder. The browser opens [NutriLens](http://127.0.0.1:8765/) automatically. Keep the terminal window open. If the browser does not open, use that link once the server is ready. This shortcut uses Windows Python, the Ubuntu-24.04 WSL environment and the existing drive D dependencies. On another computer follow [installation](#installation-and-command-line-demo) first and use `python launch_studio.py`.

1. To try the included example, select **Load rice demo** and **Start analysis**. The first run may take several minutes while models load. Subsequent runs reuse the loaded models.
2. For a new portion, click **Replace** on both photos or drop files onto their cards. Use JPG, PNG or WebP, up to 25 MB and 25 megapixels per image. Photograph the same plate empty and full, keeping its entire rim visible. Enter its actual outer diameter in cm. The initial 18 cm belongs to the example. Use the 35 mm equivalent focal length in mm, or clear the field for automatic lookup.
3. In **Recipe**, enter English food names or synonyms, one per line. Save the recipe. The browser remembers it locally. A single detected item can use a custom bulk density in g/mL. Leave density blank for the table. No actual mass or plate depth is needed.
4. Use **Depth Anything V2** for paired photos. **Metric3D** evaluates a single photo without the empty reference. MoGe remains a separate research comparison. Selecting a different method can substantially change the estimate.
5. Start analysis. Check the status before using the output. Inspect **Pipeline stages** and click the main image to enlarge it. Use the wheel or +/− to zoom, drag to pan and press Escape to close. Open **History** to revisit a run, including after a restart.

![NutriLens photo selection and settings](assets/studio.png)

### What is saved

Each studio run creates a timestamped folder under `local_runs/` containing display copies of the inputs, Grounding DINO boxes, SAM masks and overlay, depth visualizations, the final annotated image and a JSON report when successful. A two-photo run includes the eight orientation views and the two rim fits. Detection scores describe the boxes before filtering. Heatmaps use separate per-image color ranges. Their colors cannot be compared as absolute distances. The JSON report records the settings and calibration.

The local server processes one run at a time. Photos and run history remain on this computer and are excluded from Git. Nutrition lookup uses the offline table in the studio. New installations may download model weights. Keep the server on loopback. Other users of this computer can potentially view saved files. Stop it with Ctrl+C in its original terminal. Closing a browser tab alone leaves the server running.

If a run is rejected, check that the plate is light, circular and clearly separated from the background. Check that the full photo matches the recipe and the reference photo shows no food. If model loading fails, check the SAM checkpoint and the local depth model directory. A CLI launch uses the same project files as the studio.

## Installation and command-line demo

Use Python 3.10 with a compatible PyTorch and torchvision installation. Install the remaining dependencies from the repository root. SAM 2 needs its official checkpoint. Grounding DINO and Depth Anything V2 (or Metric3D for single images) download weights on first use unless cached.

~~~bash
python -m pip install -r requirements.txt
mkdir -p checkpoints
curl -fL -o checkpoints/sam2.1_hiera_large.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
python -m unittest -v test_geometry
# Local studio, or run either command-line example below instead
python launch_studio.py
python benchmark.py
python benchmark.py --image full_plate.jpg --empty-plate empty_plate.jpg --diameter 18 --focal 23
~~~

The benchmark calls the production analysis function with online nutrition disabled. It defaults to full_plate.jpg, empty_plate.jpg, recipe.rice.json, 18 cm and 23 mm equivalent. For your own photos, supply both paths, the measured outer diameter and an ingredients JSON file with an ingredients array of strings. Use --single explicitly for a single photo. The API retains its general 20 cm salad-plate preset. The demo photos lack focal EXIF data.

DAV2_MODEL can point to a local Hugging Face model directory. The workstation cache at ~/nutri-run/dav2 is used when present, otherwise the pinned public checkpoint is loaded. The optional SAM2_CHECKPOINT and METRIC3D_REPO environment variables point to a checkpoint and local Metric3D source checkout. The verification environment used Python 3.10.22, PyTorch 2.11.0+cu130, torchvision 0.26.0, Transformers 5.6.2, NumPy 2.2.6, OpenCV 4.13.0, mmengine 0.10.7, WSL2 and an RTX 3060. Metric3D revision eb5b6fac0dc155e4e52f576e304fbf11655ff339 and Grounding DINO revision a2bb814dd30d776dcf7e30523b00659f4f141c71 were used for verification.

On the original Windows workstation, open PowerShell in the project folder and run the following command. This local shortcut uses the cached models and the existing dependencies on drive D. Other machines should use the installation steps above.

~~~powershell
wsl.exe -d Ubuntu-24.04 -- bash run_rice_wsl.sh
~~~

## API

~~~bash
uvicorn main:app --host 127.0.0.1 --port 8000
# In another terminal
curl -X POST http://127.0.0.1:8000/analyze-image \
  -F 'file=@full_plate.jpg' \
  -F 'empty_plate=@empty_plate.jpg' \
  -F 'diameter_cm=18' \
  -F 'ingredients=["cooked rice","yellow rice","rice"]' \
  -F 'focal_length_35mm=23'
~~~

| Form field | Meaning |
|---|---|
| file | RGB photograph of one dish, preferably with a full visible rim |
| empty_plate | Same circular plate without food. Selects the primary profile method. Omit for single-photo compatibility. |
| ingredients | Candidate names as JSON or comma-separated text. If omitted, the API tries recipe.json and then its general list. |
| container_type | Defaults to salad_plate (20 cm). Other presets specify span only. A flat tray uses length and assumes a flat surface. |
| diameter_cm | Optional measured circular rim diameter, overriding the preset. Use the outside diameter seen in the photograph. |
| focal_length_35mm | Positive 35 mm equivalent focal length, otherwise EXIF, then 23 mm. |
| bulk_density_g_cm3 | Optional independently measured bulk density for a single detected food. |

The API can use USDA FoodData Central with a configured key. Set NUTRILENS_OFFLINE=1 to keep the nutrient lookup offline. Nutrition is derived from mass and a food match. It is not independently validated. The API writes an annotated JPEG and returns its path, base64 data, calibration metadata, item estimates and totals when available.

## Method

1. Capture the same unobstructed circular plate twice from above, with a clearly visible light rim against a darker surface. Use the same lens and crop. The caller must supply the correct empty plate. The program cannot verify identity, emptiness or physical depth from the photographs alone.
2. Segment the food only in the full photograph. Refine each rim independently using image gradients near the outer edge. Estimate a circular radius from a fitted ellipse. Plate orientation may differ because only the fitted central depth transfers between photographs.
3. For each photo, run [Depth Anything V2 Metric Indoor Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf/tree/d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f) at 0°, 90°, 180° and 270°. Undo each rotation, use a geometry grid up to 1280 pixels on the long side and calibrate each map independently against the known diameter. Average the four calibrated maps with equal weights before fitting the final rim plane at 98–99.5% of the detected radius.
4. Estimate central depth from the empty image only. Apply the radial profile below to the full-image food mask, using the full-image rim plane. This route does not subtract aligned depth maps. The latter was tested as a separate control.
5. Integrate volume and multiply by as-served density. The same mass drives nutrition and annotation.

The compatibility path without an empty photo uses Metric3D ViT-Large with its canonical focal correction and estimates cavity depth from exposed areas of the food photo. Both paths assume a centered principal point, square pixels and negligible distortion.

For a W by H image the focal length in pixels is f35 × hypot(W,H) / hypot(36,24). A pixel (u,v) at axial depth Z backprojects to Z × ((u−cx)/fx, (v−cy)/fy, 1). The known span divided by the inferred span rescales all coordinates. A missing container or a rejected calibration (including scale outside [0.15, 2]) stops mass estimation. A successful scale check alone does not validate local depth.

For a circular dish, a robust plane fit to the visible rim defines zero height. Assume an axisymmetric dish of radius R and local cavity depth h(r) = H₀ × max(0, 1 − (r/R)^(14/3)). The shape exponent is an assumption. H₀ is estimated per photo. Project exposed points onto the plane, exclude food masks, and use the annulus from 5% to 85% of R. For each point divide its signed depth below the plane by the profile factor. Take the median of sector medians across 12 sectors. Require 100 points overall, at least 20 per contributing sector and at least four contributing sectors. Reject H₀ outside (0,R). The hidden plate cannot be directly observed.

For each valid food ray let P be its axial depth at the plane, Z its observed food depth, T = min(P,Z), and q the dot product of the unit plane normal with the ray normalized to axial component 1. In centimetres the approximate contributions per pixel are

- Above the rim, (P³ − T³) / (3 fx fy).
- Beneath the rim, P² / (fx fy q) × max(0, h(r) − max(0, (Z − P) q)).

The second term approximates the footprint on the rim plane and assumes filled vertical columns down to the dish. Food flush with the rim still fills the local cavity. Occlusion, tilt, food masks and monocular depth errors can all invalidate this approximation.

## Density

Mass in grams = summed bulk volume in cm³ × bulk density in g/cm³. The working default for rice, white rice, cooked rice and yellow rice is **0.715 g/mL**. This is our arithmetic midpoint of boiled rice with fat (0.70) and boiled rice (0.73) from [FAO/INFOODS Density Database v2, pp. 16–17](https://www.fao.org/4/ap815e/ap815e.pdf#page=16). The midpoint is a project assumption for unknown preparation. Brown rice keeps its specific entry. A supplied density overrides the table for a single detected food. Air gaps are already included in a bulk measurement. Reference porosity is informational and is never deducted a second time.

For an independent density measurement, tare a graduated cup, loosely fill 100 mL with a separate sample of the same cooked batch, and weigh the contents. Repeat at least three times using the same packing method. Divide the mean grams by 100 and pass that value to --density. Record the individual readings and preparation method. Never fit density to the reference portion. Density cannot correct a failed depth reconstruction.

## Reading results

Always check the top-level status before using any mass or nutrients. Only success passes the implemented checks. The benchmark exits with code 2 for a returned non-success status. Retained numbers on rejected or partial estimates are diagnostic only.

| Status | Interpretation |
|---|---|
| calibration_failed | Scale, rim or reference depth failed. A supplied empty image never silently falls back to single-photo mode |
| insufficient_geometry | Missing usable plane, failed integration or nonpositive raw mass |
| above_rim_only | Cavity unresolved, only the visible above-rim estimate is available |
| inconsistent_geometry | More than half of valid surface samples for an item fall below the modeled floor. This is a heuristic rejection rule. |
| no_food_detected | No matching food detected |

## Experiment history

Estimates are compared to the independent scale reading after prediction. Absolute percentage error = 100 × |estimated grams − reference grams| / reference grams. Scores use the displayed mass to 0.1 g. All rows within a serving reuse one photograph. Variants were explored after seeing errors, so these observations are not a held-out test. The two servings differ in plate, portion and photograph.

### Serving A — 140 g reference and 20 cm diameter

The old preset-depth example (166.3 g, 18.79% error) is superseded. The following trials used 23 mm equivalent and 0.67 g/mL with no supplied cavity depth.

| Experiment | Estimate (g) | Absolute error (%) |
|---|---:|---:|
| Metric3D, default and explicit diameter | 6.2 | 95.57, rejected |
| MoGe-2 ViT-L | 33.0 | 76.43 |
| Depth Anything V2, original orientation | 42.5 | 69.64 |
| Narrow rim only | 45.1 | 67.79 |
| Mean of four depth maps only | 65.1 | 53.50 |
| Mean of four maps and narrow rim | 70.4 | 49.71 |

[Default](results/rice_default.json) and [explicit diameter](results/rice_explicit_20cm.json) agreed. Metric3D placed 61.16% of food samples beneath the modeled floor. [Model comparison](results/depth_comparison/README.md) used matching masks and intrinsics. [Rotation control](results/depth_diagnosis/rotation.json) yielded 42.5, 75.9, 60.1 and 81.6 g in quarter-turn order. [Fusion study](results/rice_fusion/README.md) kept all orientations with equal weights.

[Geometry diagnostics](results/depth_diagnosis/README.md) and [cross sections](results/depth_diagnosis/section.svg) show why scale alone is insufficient. The analytical fixture had 266.74 mL of food. Known-plane integration gave 266.7 mL, automatic fitting 247.6 mL, a fivefold scale distortion 247.6 mL, an added 84 cm offset 47.2 mL and a narrow rim with exact scale 265.1 mL. Independent ray integration on the real image gave 6.47, 33.56 and 44.57 g for Metric3D, MoGe-2 and Depth Anything respectively. The central half-radius disk was 99.69% masked.

### Serving B — 180 g reference and measured 18 cm diameter

The scale reference was 446 g including the plate minus [266 g empty](empty_plate_weight.jpg). The initial [provisional 20 cm run](results/plate_pair/provisional_20cm/scores.json) produced 109.1, 207.7 and 196.5 g for full only, reference profile and registered subtraction. These values were excluded once the measured diameter was available.

| Geometry | Depth (cm) | Density (g/mL) | Volume (mL) | Mass (g) | Absolute error (%) |
|---|---:|---:|---:|---:|---:|
| Full photo only, four maps | 2.293 | 0.670 | 118.5 | 79.4 | 55.89 |
| Direct registered empty surface | per pixel | 0.670 | 213.8 | 143.2 | 20.44 |
| Empty-photo fitted profile | 3.245 | 0.670 | 226.0 | 151.4 | 15.89 |
| Measured-depth control | 3.000 | 0.670 | 198.0 | 132.7 | 26.28 |
| Measured-depth control | 3.000 | 0.715 | 198.0 | 141.6 | 21.33 |
| **Current empty-photo profile** | **3.245** | **0.715** | **226.0** | **161.6** | **10.22** |

The [paired experiment](results/plate_pair/README.md) found a 42.55° rotation and 99.26% outline overlap. Registration was needed only for direct subtraction. The [3 cm ruler control](results/plate_pair/measured_depth/predictions.json) tested 0.60, 0.70, 0.80 and 0.90 g/mL, producing 118.8, 138.6, 158.4 and 178.2 g. The [published-density check](results/plate_pair/measured_depth/published_scores.json) yielded 138.6, 141.6 and 144.6 g for 0.70, 0.715 and 0.73. The implied 0.909 g/mL derived from the reference was excluded from inference.

The [initial density-only recalculation](results/plate_pair/empty_depth_0715.json) used the unrounded fitted depth. It overestimated the ruler depth by 2.45 mm, partially compensating for other errors. All volume in this example fell below the rim. The 18.4 g shortfall cannot be attributed to density alone. Further evaluation should use independently measured densities and previously unseen servings, reporting failures separately.

### Reproduction and scope

- Current demonstration — `python benchmark.py`. Test the HTTP route with `python -m unittest -v check_rice_api` after installing httpx and the model checkpoints.
- Historical single-image check — `python benchmark.py --single --image assets/step1_input_rice.jpg --density 0.67`. Exit code 2 is expected for this rejected example.
- Historical WSL scripts — run compare_depth_wsl.sh, diagnose_wsl.sh, rice_fusion_wsl.sh and plate_pair_wsl.sh in that order on the original workstation. These use the local model caches described in the linked reports and regenerate historical outputs. Historical runs explicitly retain 0.67.
- Offline controls — measured_depth_control.py, then rice_density_reference.py use saved experimental inputs. The main API reads uploaded photos and model weights independently of all stored results.

## References

1. Camera & Imaging Products Association. Table 1 defines 35 mm equivalent focal length using the image diagonal. [CIPA DCG-X002-2015, camera specifications](https://www.cipa.jp/std/documents/e/CIPA_DCG-X002-2015-E.pdf)
2. Open3D. The depth-image backprojection equations give camera coordinates from axial depth and pinhole intrinsics. [PointCloud.create_from_depth_image](https://www.open3d.org/docs/release/python_api/open3d.geometry.PointCloud.html#open3d.geometry.PointCloud.create_from_depth_image)
3. OpenStax, *Calculus Volume 3*, §5.7. The change-of-variables rule supplies the volume factor for uniform scaling and the Jacobian used in the pinhole volume derivation. [Change of Variables in Multiple Integrals](https://openstax.org/books/calculus-volume-3/pages/5-7-change-of-variables-in-multiple-integrals)
4. OpenStax, *Calculus Volume 3*, §5.3. The polar area element gives the disk integral used to derive the project's cavity coefficient. [Double Integrals in Polar Coordinates](https://openstax.org/books/calculus-volume-3/pages/5-3-double-integrals-in-polar-coordinates)
5. NumPy. These references define the operations used for span estimation, fallback depth and bounds. The numerical thresholds are project choices. [Percentile](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html) and [clip](https://numpy.org/doc/stable/reference/generated/numpy.clip.html)
6. Point Cloud Library. The least-squares plane passes through the centroid and has a normal along the direction of least variance. [Estimating Surface Normals in a PointCloud](https://pointclouds.org/documentation/tutorials/normal_estimation.html)
7. Oklahoma State University, *Rain or Shine*, §2.7. The definitions of pore fraction, particle density and bulk density give the packing relation. Applying it to food requires a consistent definition of the particle volume and a food-specific density. [Terminology](https://open.library.okstate.edu/rainorshine/chapter/2-7-terminology/)
8. National Institute of Standards and Technology, *Dataplot*. NIST documents both sign conventions for relative error and the absolute-value form. This report uses estimate minus reference. [Relative Error](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/relerr.htm)
9. OpenStax, *Calculus Volume 3*, §6.6. The area element of a parametrized surface gives the local projected pixel footprint on a plane. [Surface Integrals](https://openstax.org/books/calculus-volume-3/pages/6-6-surface-integrals)
