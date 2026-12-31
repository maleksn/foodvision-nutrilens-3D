# Rice depth comparison

Run `wsl.exe -d Ubuntu-24.04 -- bash compare_depth_wsl.sh` from the project root on this workstation. The local launcher uses the existing Python environment and weights. Run `python score_depth.py` separately to re-score the saved JSON files without loading models.

## Shared protocol

One photo and one independently reported reference mass. The inference program has no reference mass input. It uses assets/step1_input_rice.jpg, recipe.rice.json, 20 cm diameter, 23 mm equivalent focal length and the historical rice bulk density of 0.67 g/cm³. No known dish depth is supplied. The three runs share the production detection, segmentation, scale calibration, rim fitting, cavity estimation, mass integration and rejection checks. Each depth adapter returns axial depth in metres at the source resolution. The single-photo compatibility route uses Metric3D. The paired studio demonstration uses Depth Anything V2.

- Metric3D ViT-Large uses the existing production preprocessing and canonical focal correction.
- [Depth Anything V2 Metric Indoor Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf/tree/d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f) uses its packaged DPT image processor and bicubic depth upsampling. Its model accepts RGB. The shared geometric calculations use the 23 mm equivalent focal length.
- [MoGe-2 ViT-L](https://huggingface.co/microsoft/moge-2-vitl/tree/5d29d9b5bfe84bf9bb6426e0222894818865d5a8) uses RGB scaled to [0,1], horizontal field of view derived from the same focal length, default inference resolution and float32. [Source revision](https://github.com/microsoft/MoGe/tree/7ff472ddecc2f05fa2efc5396337b3e0de5f7247) and [utils3d_moge](https://github.com/EasternJournalist/utils3d-moge/tree/62f09d58509485564e24d5d9f6aac9ee9ebc0c37) are in ~/nutri-run/MoGe and ~/nutri-run/libs/utils-src. The local checkpoint is ~/nutri-run/moge2.pt. The Depth Anything files are in ~/nutri-run/dav2.

The scoring step checks common image and segmentation fingerprints where available, focal length, circle and recipe. It compares returned masses as displayed to 0.1 g. Missing weights are left unscored. A partial or rejected raw value only describes the failure. A successful status means the checks passed on this image. It does not demonstrate general accuracy.

## Results against 140 g

| Model | Raw g | Absolute error g | Absolute error % | Volume cm³ | Fitted dish depth cm | Below floor % | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| [Depth Anything V2](dav2.json) | 42.5 | 97.5 | 69.64 | 63.5 | 1.154 | 17.57 | success |
| [MoGe-2](moge2.json) | 33.0 | 107.0 | 76.43 | 49.3 | 0.544 | 18.87 | success |
| [Metric3D](metric3d.json) | 6.2 | 133.8 | 95.57 | 9.2 | 1.004 | 61.16 | inconsistent_geometry |

All three runs matched on the image, food mask, circle candidate, recipe and focal length. Depth Anything V2 was closest on this photo. Even this estimate missed by 97.5 g. The shared density would require about 209 cm³ for 140 g, far above all reconstructed volumes. This is a post-hoc consistency check only. Independent measurements of bulk density and dish depth would help separate the possible causes.

[Scored output](scores.json)
