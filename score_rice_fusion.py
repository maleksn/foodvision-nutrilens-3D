"""Compare already saved measurements to the independent reference."""
from pathlib import Path
import json
out=Path('results/rice_fusion')
data=json.loads((out/'measurements.json').read_text())
prior=json.loads(Path('results/depth_diagnosis/rotation.json').read_text())
assert [r['mass_g'] for r in data['checks']]==[r['raw_mass_g'] for r in prior]
base=data['runs']['baseline']['weight_g']
reference_g=140
rows={}
for name,r in data['runs'].items():
    m=r['weight_g']
    err=abs(reference_g-m)
    gain=abs(reference_g-base)-err
    rows[name]=dict(mass_g=m,abs_error_g=round(err,2),abs_error_pct=round(100*err/reference_g,2),
                    gain_g=round(gain,2),gain_pct_points=round(100*gain/reference_g,2),
                    relative_error_reduction_pct=round(100*gain/abs(reference_g-base),2))
report=dict(reference_g=reference_g,results=rows)
print(json.dumps(report,indent=2))
(out/'scores.json').write_text(json.dumps(report,indent=2)+'\n')
