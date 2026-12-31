"""Compare published bulk densities using the saved 3 cm geometry. No reference weight in inference."""
from pathlib import Path
import json, math
folder=Path('results/plate_pair/measured_depth')
volume=json.loads((folder/'predictions.json').read_text())['same_density'][1]
assert volume['depth_cm']==3 and volume['density']==.67
values={'previous':.67,'boiled_with_fat':.70,'midpoint':(.70+.73)/2,'boiled':.73}
report=dict(source='https://www.fao.org/4/ap815e/ap815e.pdf#page=16',note='Midpoint is an equal-weight assumption across two preparations, not a measured population mean.',depth_cm=3,volume_ml=volume['volume_ml'],predictions={})
for name,rho in values.items():
    grams=volume['volume_ml']*rho
    report['predictions'][name]=dict(g_per_ml=rho,grams=grams)
assert round(report['predictions']['previous']['grams'],1)==volume['grams']
p=folder/'published_density.json'
p.write_text(json.dumps(report,indent=2)+'\n')
ref=json.loads((folder/'scores.json').read_text())['reference_g']
scores={}
for name,r in json.loads(p.read_text())['predictions'].items():
    g=round(r['grams'],1)
    scores[name]=dict(display_g=g,shortfall_g=round(ref-g,1),error_pct=round(abs(g-ref)*100/ref,2))
print(scores)
(folder/'published_scores.json').write_text(json.dumps(dict(reference_g=ref,scores=scores),indent=2)+'\n')
