from pathlib import Path
import json
folder=Path("results/plate_pair")
m=json.loads((folder/"measurements.json").read_text())
reference=446-266
scores={"reference_g":reference,"diameter_cm":m["diameter_cm"]}
for key in ("full_only","empty_depth_same_profile","paired"):
    data=m[key]
    if not data:continue
    w=data["weight_g"]
    scores[key]=dict(g=w,signed_error_g=round(w-reference,1),
        absolute_error_pct=round(abs(w-reference)*100/reference,2),
        geometry_check=bool(w>0 and data["below_floor_fraction"]<=.5))
print(scores)
(folder/"scores.json").write_text(json.dumps(scores,indent=2)+'\n')