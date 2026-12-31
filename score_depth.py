"""Score saved results only. No inference or calibration imports."""
import json
from pathlib import Path

folder = Path("results/depth_comparison")
reference = 140.0
rows = []
common = {}
for model in ("metric3d", "dav2", "moge2"):
    data = json.loads((folder / (model + ".json")).read_text())
    meta = data["experiment"]
    for field in ("image_sha256", "fx_px", "rim_candidate", "mask_sha256"):
        if field in meta and common.setdefault(field, meta[field]) != meta[field]:
            raise ValueError(f"Different {field} for {model}")
    if common.setdefault("ingredients", data["ingredients"]) != data["ingredients"]:
        raise ValueError("Recipe changed")
    cal = data.get("calibration", {})
    item = data.get("items", [{}])[0]
    mass = data.get("total_meal", {}).get("weight_g")
    if mass is not None:
        assert cal["known_container_cm"] == 20 and cal["focal_length_35mm"] == 23
        assert item["density_g_cm3"] == .67 and len(data["items"]) == 1
    rows.append(dict(model=model, status=data["status"], accepted=data["status"]=="success",
                     raw_g=mass, signed_error_g=round(mass-reference, 2) if mass is not None else None,
                     absolute_error_pct=round(abs(mass-reference)*100/reference, 2) if mass is not None else None,
                     volume_cm3=item.get("bulk_volume_cm3"), cavity_cm=cal.get("cavity_depth_cm"),
                     below_floor_fraction=item.get("below_floor_fraction")))
report = dict(reference_g=reference, shared_inputs=common, results=rows)
text = json.dumps(report, indent=2)
(folder / "scores.json").write_text(text + "\n")
print(text)
