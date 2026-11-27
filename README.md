# NutriLens 3D: Monocular Food Volume & Macronutrient Estimation Pipeline
### Technical Research Report & System Documentation
**Target Environment:** WSL2 (Ubuntu 22.04 LTS) | NVIDIA GeForce RTX 3060 12GB | Python 3.10 | FastAPI | PyTorch 2.5.1+cu124  
**Primary Application:** React Native Expo Mobile App Integration  
**Author:** Malek Abu Snaineh - Department of Computer Science, Palestine Polytechnic University

---

## Executive Summary
NutriLens 3D is a local, privacy-preserving, zero-shot computer vision system designed to estimate food mass (grams) and nutritional macronutrients (calories, protein, carbohydrates, fats) from a **single uncalibrated smartphone photo** without requiring physical fiducial markers (e.g., coins, credit cards, or checkerboards).

On one Samsung Galaxy S23 Ultra photo, the corrected geometry returned 166.3 g of rice against a 140.0 g scale reading. Both reruns overestimated the serving by 26.3 g (18.79%). [8]

---

## 1. Deep Learning Model Stack

The pipeline uses three foundational computer vision models running concurrently in local GPU/CPU memory (cached on disk `D:` at `/mnt/d/AI_Models_Cache/` to preserve system drive space):

```
+---------------------------------------------------------------------------------------+
|                                    INPUT IMAGE                                        |
|                          (Smartphone Photo, e.g. S23 Ultra)                           |
+-------------------------------------------+-------------------------------------------+
                                            |
                    +-----------------------+-----------------------+
                    |                                               |
                    v                                               v
+---------------------------------------+       +---------------------------------------+
|         Grounding DINO (CPU)          |       |         Metric3D v2 (CUDA)            |
|   `IDEA-Research/grounding-dino-tiny` |       |     `yvanyin/metric3d_vit_large`      |
|  - Open-vocabulary 2D object detection|       |  - Monocular zero-shot metric depth   |
|  - Dynamic text prompt queries        |       |  - Canonical camera space normalization|
|  - NMS IoU overlap deduplication      |       |  - 3D point cloud backprojection      |
+-------------------+-------------------+       +-------------------+-------------------+
                    |                                               |
                    v                                               |
+---------------------------------------+                           |
|           SAM 2.1 (CUDA)              |                           |
|       `facebook/sam2.1-hiera-large`   |                           |
|  - Sub-pixel instance segmentation    |                           |
|  - Precise food contact masks         |                           |
+-------------------+-------------------+                           |
                    |                                               |
                    +-----------------------+-----------------------+
                                            |
                                            v
                    +-----------------------------------------------+
                    |     Container Auto-Calibration & Cavity Model |
                    |       (Hough Transform + Concave Bed Model)   |
                    +-----------------------+-----------------------+
                                            |
                                            v
                    +-----------------------------------------------+
                    |       3D Volume & Mass Integration Engine     |
                    |         (Porosity Adjustment + Density)       |
                    +-----------------------+-----------------------+
                                            |
                                            v
                    +-----------------------------------------------+
                    |        USDA FoodData Central API Client       |
                    |         (Real-time Nutrition & Macros)        |
                    +-----------------------+-----------------------+
                                            |
                                            v
                    +-----------------------------------------------+
                    |         React Native Expo JSON Payload        |
                    |             (Item weights, macros)            |
                    +-----------------------------------------------+
```

### Model Specifications
| Model Component | Architecture / HuggingFace ID | Compute Device | Memory Footprint | Primary Role |
| :--- | :--- | :--- | :--- | :--- |
| **2D Detection** | `IDEA-Research/grounding-dino-tiny` | CPU | ~780 MB RAM | Open-vocabulary candidate localization (food items & plates) |
| **Segmentation** | `sam2.1_hiera_large.pt` (Meta AI) | CUDA (RTX 3060) | ~2.8 GB VRAM | High-precision binary masks for irregular food boundaries |
| **Metric Depth** | `metric3d_vit_large` (YvanYin) | CUDA (RTX 3060) | ~3.1 GB VRAM | Continuous metric depth estimation ($Z$ in meters) |
| **Nutrition Lookup**| USDA FoodData Central REST API | Cloud HTTP | Lightweight | Nutrient lookup for the estimated serving mass |

---

## 2. Container Calibration and Cavity Modeling

The pipeline uses the preset plate diameter to estimate scene scale. When every reconstructed length is multiplied by the same factor, the reconstructed volume scales by the cube of that factor. The dish cavity depth is a separate preset in centimeters. Section 3 gives the geometry and section 6 reports the single-image benchmark. [3]

---

## 3. Mathematical & Physical Formulations

### 1. Camera intrinsics

Let $W,H$ be image dimensions in pixels and $f_{35}$ the 35 mm equivalent focal length. CIPA defines equivalence using the diagonal of a 36 × 24 mm frame. For square pixels, a rectilinear image and an equivalent focal length describing the delivered field of view, the corresponding estimate in pixels is [1]

$$
f_x=f_y\approx f_{35}\frac{\sqrt{W^2+H^2}}{\sqrt{(36\,\mathrm{mm})^2+(24\,\mathrm{mm})^2}}.
$$

The implementation in `main.py` uses this diagonal estimate and assumes a centered principal point $(c_x,c_y)=(W/2,H/2)$. Cropping can change the delivered field of view. [1, 2]

### 2. 3D ray backprojection

For an undistorted pinhole pixel $(u,v)$, let $Z$ be depth along the optical axis in meters. Its camera coordinates and unnormalized ray direction are [2]

$$
\mathbf q=\left((u-c_x)/f_x,\ (v-c_y)/f_y,\ 1\right),\qquad (X,Y,Z)=Z\mathbf q.
$$

### 3. Container metric scale calibration

For valid container points expressed in centimeters, let $Q_p$ denote the $p$th percentile. The code estimates a diameter from the larger of two coordinate spans. It scales all three coordinates by the same dimensionless factor. The percentile choices and clipping limits come from `container_calibrator.py`. [3, 5]

$$
D_{\rm est}=\max_{a\in\{X,Y\}}\bigl(Q_{98}(a)-Q_2(a)\bigr),\qquad
s=\operatorname{clip}(D_{\rm known}/D_{\rm est},0.15,1.50),\qquad
\mathbf p_{\rm calib}=s\mathbf p.
$$

Both diameters must use the same unit. The ratio applies on the valid-span path. A bound can prevent the rescaled span from reaching the preset diameter.

### 4. Base plane fitting

`volume_integrator.py` samples candidate planes in 100 RANSAC trials over the exposed container points, then refines the fit by orthogonal least squares. For fitted points with centroid $\bar{\mathbf p}$, the unit normal $\mathbf n$ is the right singular vector of the centered point matrix for the smallest singular value. The plane passes through the centroid. Substituting the camera ray $Z\mathbf q$ gives its intersection depth in the same length unit as the fitted points. [2, 6]

$$
\mathbf n\cdot\mathbf p+d=0,\qquad d=-\mathbf n\cdot\bar{\mathbf p},\qquad
Z_{\rm plane}=-d/(\mathbf n\cdot\mathbf q).
$$

A visible intersection requires a nonzero denominator and positive depth.

### 5. Food volume and mass

**Above the rim.** Use centimeters for all depths below. Let $b$ be the base depth and $t=\min(Z_{\rm food},b)$ the clipped top depth. At axial depth $z$, one pinhole pixel spans $z/f_x$ by $z/f_y$ in a frontoparallel slice. Integrating that slice area gives the pixel frustum volume. The integral is exact for constant endpoint depths within the pixel. The image sum samples varying surfaces at pixel centers. [2, 3]

$$
\Delta V=\int_t^b\frac{z^2}{f_xf_y}\,dz
=(b-t)\frac{b^2+bt+t^2}{3f_xf_y},\qquad
V_{\rm above}\approx\sum_{\rm accepted\ food\ pixels}\Delta V.
$$

**Contact area.** The fitted-plane path samples the local footprint area at each accepted food pixel center. Here $\mathbf n$ is a unit normal and $\mathbf q$ is the pixel's ray direction. The area element follows from the magnitude of the cross product of the image-coordinate derivatives of $\mathbf p=b\mathbf q$. [2, 9]

$$
\frac{dA_{\rm plane}}{du\,dv}=\frac{b^2}{f_xf_y\,|\mathbf n\cdot\mathbf q|}.
$$

The implementation sums these samples to estimate $A_{\rm contact}$. On its fallback path, it uses the 95th percentile of food depths for $b$ and sums $Z_{\rm food}^2/(f_xf_y)$ over the food mask for contact area. [2, 5]

**Below the rim.** Consider a circular well of radius $R$ and depth $H$. Assume its floor rises from the center as $H(r/R)^n$ for $0\le r\le R$ and $n>0$. When filled to the rim, the hidden thickness is $H[1-(r/R)^n]$. Integrating over the full disk gives the mean thickness as a fraction of $H$. [4]

$$
\alpha=\frac{1}{\pi R^2H}\int_0^R H[1-(r/R)^n]\,2\pi r\,dr
=\frac{n}{n+2}.
$$

A paraboloid gives $\alpha=1/2$ at $n=2$. The pipeline uses 0.70, approximately the value at $n=4.67$. For a partially covered dish, the exact volume for this profile would require integrating the hidden thickness over the actual filled region. The implementation estimates it from area alone, using a project reference area of 145 cm². [4, 5]

$$
H_{\rm eff}=H\,\operatorname{clip}\left(\frac{A_{\rm contact}}{145\,\mathrm{cm^2}},0,1\right),\qquad
V_{\rm cavity}\approx 0.70\,A_{\rm contact}H_{\rm eff},\qquad
V_{\rm bulk}=V_{\rm above}+V_{\rm cavity}.
$$

**Mass.** Let $\Phi$ be the fraction of bulk volume occupied by gaps between food pieces, and $\rho_{\rm particle}$ the mass per unit volume of the pieces themselves, including their moisture. Neglecting the mass of air in the gaps gives [7]

$$
V_{\rm net}=(1-\Phi)V_{\rm bulk},\qquad
M=\rho_{\rm particle}V_{\rm net}=\rho_{\rm bulk}V_{\rm bulk},\qquad
\rho_{\rm bulk}=(1-\Phi)\rho_{\rm particle}.
$$

With volume in cm³ and density in g/cm³, mass is in grams. A density measured by weighing a filled cup already includes packing gaps and belongs in the bulk-density term. The rice density and porosity used in section 6 are project presets.

---

## 4. System Architecture: User Selection vs. AI Automation

To resolve the design question: *"Should the user choose the plate size or does AI choose automatically?"*, NutriLens implements the **Smart Hybrid Architecture (Zero-Friction Default + 1-Tap Override)**:

1. **AI Auto-Selection by Default:**
   The backend inspects container diameter in pixels, rim curvature, and distance. It automatically selects the optimal container preset (e.g. `salad_plate` $20\text{ cm}$ with $1.2\text{ cm}$ cavity). The user gets an immediate estimate without touching any setting.
2. **Interactive 1-Tap Chips in React Native Expo:**
   The API returns a `container_options` array in the JSON response. The mobile client renders these options as chips:
   `[ Salad Plate 20cm ✓ | Dinner Plate 25cm | Deep Bowl 15cm | Flat Tray ]`
   If the user wishes to switch containers, tapping a chip re-calculates the weight instantly on the client or via a lightweight query.

```json
"container_options": [
  {
    "id": "salad_plate",
    "name_ar": "صحن وسط / مقعر (20 سم)",
    "name_en": "Salad / Side Plate (20cm)",
    "diameter_cm": 20.0,
    "cavity_depth_cm": 1.2,
    "is_selected": true
  },
  {
    "id": "dinner_plate",
    "name_ar": "صحن عشاء كبير (25 سم)",
    "name_en": "Dinner Plate (25cm)",
    "diameter_cm": 25.0,
    "cavity_depth_cm": 0.6,
    "is_selected": false
  },
  {
    "id": "round_bowl",
    "name_ar": "زبدية شوربة / حبوب (15 سم)",
    "name_en": "Deep Bowl (15cm)",
    "diameter_cm": 15.0,
    "cavity_depth_cm": 3.5,
    "is_selected": false
  },
  {
    "id": "flat_tray",
    "name_ar": "صينية / لوح مسطح (0 سم تجويف)",
    "name_en": "Flat Board / Tray (0cm cavity)",
    "diameter_cm": 25.0,
    "cavity_depth_cm": 0.0,
    "is_selected": false
  }
]
```

---

## 5. How to Use (Installation & Quickstart)

### Repository Structure
```text
foodvision-nutrilens-3D/
├── main.py                  # FastAPI server & end-to-end 3D inference pipeline
├── container_calibrator.py  # Container/plate detection, Hough rim isolation & metric scale calibration
├── volume_integrator.py     # Support plane fitting, power-law cavity modeling & porosity integration
├── usda_client.py           # USDA FoodData Central API client + offline nutritional fallback
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template (USDA_API_KEY, SAM2_CHECKPOINT)
├── recipe.example.json      # Optional default ingredients list template
└── assets/                  # Sample photos and benchmark overlays
```

### 5.1 Prerequisites & Installation

* **Python:** `3.10+`
* **Hardware:** NVIDIA GPU with CUDA (`>= 6 GB VRAM` recommended for SAM 2.1 + Metric3D v2), or CPU fallback (slower).
* **System tools:** `git`

```bash
# 1. Clone the repository
git clone https://github.com/maleksn/foodvision-nutrilens-3D.git
cd foodvision-nutrilens-3D

# 2. Create and activate a Python virtual environment
python3 -m venv venv
source venv/bin/activate        # On Windows PowerShell: .\venv\Scripts\Activate.ps1

# 3. Install PyTorch (match your CUDA version from https://pytorch.org/get-started/locally/)
# Example for CUDA 12.4:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Install project dependencies (FastAPI, Transformers, OpenCV, SAM 2.1, etc.)
pip install -r requirements.txt
```

### 5.2 Download Model Weights & Configure `.env`

1. **SAM 2.1 Checkpoint (Required):** Download `sam2.1_hiera_large.pt` from Meta's official SAM 2.1 release into `./checkpoints/`:
   ```bash
   mkdir -p checkpoints
   curl -L -o checkpoints/sam2.1_hiera_large.pt \
     https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
   ```
   *(Grounding DINO `IDEA-Research/grounding-dino-tiny` and Metric3D v2 `metric3d_vit_large` download automatically via HuggingFace and `torch.hub` on first startup. You can optionally set `HF_HOME` and `TORCH_HOME` to control where they are cached.)*

2. **Environment Configuration (Optional):** Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   Add a free [USDA FoodData Central API key](https://fdc.nal.usda.gov/api-key-signup.html) to `USDA_API_KEY` if you want live cloud nutrition lookups. If omitted, `usda_client.py` automatically falls back to built-in standard nutritional profiles.

---

### 5.3 Start the Backend Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Verify the server is online:
```bash
curl -s http://127.0.0.1:8000/health
# Expected Output: {"status":"online","device":"cuda","gpu_name":"...","models_loaded":[],"sam2_checkpoint_found":true}
```
You can also open the interactive Swagger UI in your browser at `http://127.0.0.1:8000/docs`.

---

### 5.4 Run Inference on the Sample Image (or Your Own Photo)

Test right away using the included sample rice photo (`assets/step1_input_rice.jpg`, ground truth `140.0 g`):

#### Using `curl`
```bash
curl -X POST "http://127.0.0.1:8000/analyze-image" \
  -F "file=@assets/step1_input_rice.jpg" \
  -F 'ingredients=["cooked rice","yellow rice","rice"]' \
  -F "container_type=salad_plate" \
  -F "focal_length_35mm=23.0"
```

#### Using Python (`requests`)
```python
import requests

url = "http://127.0.0.1:8000/analyze-image"
with open("assets/step1_input_rice.jpg", "rb") as img:
    resp = requests.post(
        url,
        files={"file": img},
        data={
            "ingredients": "cooked rice, yellow rice, rice",
            "container_type": "salad_plate",
            "focal_length_35mm": "23.0",
        },
        timeout=120,
    )
data = resp.json()
print("Total weight (g):", data["total_meal"]["weight_g"])
print("Calories (kcal):", data["total_meal"]["calories"])
```

#### Key API Request Fields:
* `file` *(Required, Binary)*: JPEG or PNG food photo.
* `ingredients` *(Optional, String or JSON array)*: Comma-separated or JSON list of candidate food labels (e.g. `"cooked rice, chicken, broccoli"`). If omitted, reads `recipe.json` (if present) or defaults to general food categories.
* `container_type` *(Optional, String)*: Preset identifier (`"salad_plate"`, `"dinner_plate"`, `"round_bowl"`, `"small_glass_bowl"`, `"flat_tray"`, or `"default_plate"`). Defaults to `"dinner_plate"` in the API if omitted (`"salad_plate"` recommended for standard 20 cm side plates).
* `focal_length_35mm` *(Optional, Float)*: Explicit 35mm equivalent focal length in mm (e.g. `23.0` for S23 Ultra wide lens, `24.0` for iPhone 15 Pro). If omitted, automatically extracted from EXIF or defaulted to `23.0`.

---

### 5.5 How to Add a New Container or Custom Cavity Depth
Container profiles are defined in `container_calibrator.py` in the `STANDARD_CONTAINERS` dictionary.

To add a new container (e.g., an Oval Pasta Dish):
Open `container_calibrator.py` and add your entry:

```python
STANDARD_CONTAINERS = {
    # Existing containers...
    "oval_pasta_dish": {
        "type": "circular",
        "diameter_cm": 22.0,            # Outer rim major diameter in cm
        "cavity_depth_cm": 2.0,         # Depth from rim down to dish floor in cm
        "name_ar": "صحن باستا بيضاوي مقعر (22 سم)",
        "name_en": "Oval Pasta Dish (22cm, 2cm cavity)"
    }
}
```

---

### 5.6 How to Add New Foods, Porosities, and Densities
Food intrinsic density ($\rho_{\text{intrinsic}}$) and inter-granular packing porosity ($\Phi_{\text{food}}$) tables reside in `usda_client.py` and `volume_integrator.py`, combining to form effective bulk density $\rho_{\text{bulk}} = (1 - \Phi_{\text{food}}) \cdot \rho_{\text{intrinsic}}$. [7]

#### Adding Inter-Granular Packing Porosity ($\Phi_{\text{food}}$) in `volume_integrator.py`:
```python
FOOD_POROSITY_TABLE = {
    "cooked rice": 0.18,      # 18% inter-granular void space between rice kernels
    "french fries": 0.40,     # 40% stacking void space between potato strips
    "cooked pasta": 0.20,     # 20% void space
    "fluffy quinoa": 0.25,    # 25% void space
    "peanut butter": 0.00,    # 0% void space (continuous dense paste)
}
```

#### Adding Intrinsic Cooked Food Density ($\rho_{\text{intrinsic}}$) in `usda_client.py`:
```python
FOOD_DENSITY_TABLE = {
    "rice": 0.82,             # Intrinsic hydrated starch kernel g/cm^3
    "cooked rice": 0.82,
    "chicken": 0.95,          # Cooked chicken breast g/cm^3
    "beef": 1.05,
    "salmon": 0.98,
    "broccoli": 0.45,
    "mashed potatoes": 1.05
}
```

---

### 5.7 How to Override Camera Focal Length for Different Smartphones
If images are sent from mobile clients that strip EXIF tags (e.g., compressed uploads via WhatsApp or Telegram), pass `focal_length_35mm` in the API form:

| Smartphone Device | Main Camera Lens | Sensor Size | 35mm Equivalent Focal Length |
| :--- | :--- | :--- | :--- |
| **Samsung Galaxy S23 / S24 Ultra** | 200MP Wide ($f/1.7$) | 1/1.3" | `23.0` mm |
| **iPhone 14 / 15 / 16 Pro** | 48MP Main ($f/1.78$) | 1/1.28" | `24.0` mm |
| **Google Pixel 7 / 8 / 9 Pro** | 50MP Wide ($f/1.68$) | 1/1.31" | `25.0` mm |
| **Standard Ultra-Wide Mode (All phones)** | Ultra-Wide ($f/2.2$) | 1/2.55" | `13.0` mm |

In Python / React Native Expo, specify:
```javascript
formData.append('focal_length_35mm', '23.0');
```

---

## 6. Real Benchmark Results & Multi-Item Validation

### Single-Item Scale Benchmark (Samsung Galaxy S23 Ultra)
**Input Image:** [`assets/step1_input_rice.jpg`](assets/step1_input_rice.jpg) (`photo_2026-09-28_15-42-47.jpg`)  
**Ground Truth Weight:** **`140.0 g`** (Cooked yellow seasoned rice on a ceramic side plate)

### Benchmark runs on November 27, 2026

Both requests used `/analyze-image`, the `salad_plate` preset, a 23.0 mm equivalent focal length, and the ingredient prompts cooked rice, yellow rice, and rice. The benchmark ran under WSL2 on an RTX 3060 with Python 3.10.12, PyTorch 2.11.0 and Transformers 5.6.2.

| Run | Estimated mass | Error vs. 140.0 g scale reading | API time |
| :--- | ---: | ---: | ---: |
| Cold, including model loading | 166.3 g | +26.3 g (+18.79%) | 107.57 s |
| Warm, with models loaded | 166.3 g | +26.3 g (+18.79%) | 8.44 s |

For a positive scale reading $M_{\rm ref}$, signed percentage error is $100(\hat M-M_{\rm ref})/M_{\rm ref}$ in percent, where $\hat M$ is the estimate. A positive value means the estimate is high. [8]

Both requests returned 247.3 cm³ of bulk volume and 202.8 cm³ of net volume. Nutrient values use the API's matched USDA food entry. [8]

#### Annotated rice benchmark

| Original photo | Benchmark overlay |
| :---: | :---: |
| ![Original benchmark photo of yellow rice on a ceramic plate](assets/step1_input_rice.jpg) | ![Benchmark overlay showing the rice mask, 166 g, and 186 kcal](assets/corrected_rice_benchmark.jpg) |
| Digital scale reading of **140.0 g** | API estimate of **166.3 g** and **186.2 kcal**. The overlay displays whole numbers. |

#### Warm API response excerpt

```json
{
  "status": "success",
  "elapsed_seconds": 8.44,
  "total_meal": {
    "weight_g": 166.3,
    "calories": 186.2,
    "protein_g": 8.5,
    "carbs_g": 28.7,
    "fat_g": 1.2
  },
  "items": [
    {
      "label": "rice",
      "weight_g": 166.3,
      "bulk_volume_cm3": 247.3,
      "net_volume_cm3": 202.8,
      "density_g_cm3": 0.82,
      "porosity": 0.18,
      "box": [
        190,
        444,
        775,
        955
      ],
      "macros": {
        "calories": 186.2,
        "protein_g": 8.5,
        "carbs_g": 28.7,
        "fat_g": 1.2,
        "source": "USDA FoodData Central",
        "matched_desc": "Dirty rice"
      }
    }
  ],
  "calibration": {
    "container_detected": true,
    "container_type": "salad_plate",
    "scale_factor": 0.2308,
    "camera_distance_cm": 22.1,
    "estimated_container_cm": 86.6,
    "known_container_cm": 20.0,
    "cavity_depth_cm": 1.2
  }
}
```

### Earlier Multi-Item & Multi-Container Visual Results

| Metric3D v2 Depth Estimation | Multi-Item Weight & Macro Overlay | Multi-Container Meal-Prep Segmentation |
| :---: | :---: | :---: |
| ![Metric3D Depth Map](assets/multi_item_depth_map.jpg) | ![Multi-Item Chicken & Fries Result](assets/multi_item_result.jpg) | ![Multi-Container Meal Prep Validation](assets/meal_prep_validation.jpg) |
| Side-by-side input RGB and calibrated Metric3D v2 metric depth map (mean distance `58.8 cm`). | Shredded cooked chicken (`114g, 200 kcal`) + French fries (`26g, 77 kcal`) on a single plate. | Grounding DINO + SAM 2.1 food masks paired with Metric3D depth across 7 containers. |

---

## 7. Key Findings for University Thesis / Academic Paper

1. **Container size affects volume through cubic scaling.** This relationship applies when all reconstructed lengths change by the same factor. [3]
2. **The cavity model estimates hidden volume.** The model uses the estimated food footprint, preset dish depth and a power-law profile. [4]
3. **Local inference time.** The warm benchmark took 8.44 seconds on the RTX 3060 system.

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
