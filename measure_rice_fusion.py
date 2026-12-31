"""Factorial comparison on one image, no reference weight."""
from diagnose_geometry import CACHE, rays
from container_calibrator import fit_plane_ransac_svd, compute_container_scale
from unittest.mock import patch
import volume_integrator as v
import numpy as np
import json, hashlib
from pathlib import Path

out=Path("results/rice_fusion")
out.mkdir(parents=True,exist_ok=True)
a=np.load(CACHE/'dav2.npz')
meta=json.loads((CACHE/'dav2.json').read_text())['experiment']
mask,circle,box=a['mask'],a['circle'],a['box']
assert hashlib.sha256(mask.tobytes()).hexdigest()==meta['mask_sha256']
assert hashlib.sha256(Path('assets/step1_input_rice.jpg').read_bytes()).hexdigest()==meta['image_sha256']
f=meta['fx_px']
cx,cy=mask.shape[1]/2,mask.shape[0]/2
D=rays(mask.shape,f)
x,y,r=circle
yy,xx=np.indices(mask.shape)
radius=np.hypot(xx-x,yy-y)/r
band=(radius>.98)&(radius<.995)&~mask
def measure(z,narrow):
    cloud=D*z[...,None]
    if narrow:
        plane,_=fit_plane_ransac_svd(cloud[band],inlier_thresh=.004)
        ray=D[round(y),round(x)]
        center=ray*(-plane[1]/(plane[0]@ray))
        info=dict(plane_source='rim_annulus',rim_center_3d=center)
    else:
        plane,info=v.fit_global_container_plane(box,cloud,[mask],circle,True)
    h,source,sectors=v.estimate_cavity(cloud,[mask],plane,info,10)
    with patch.object(v,'calculate_macros',return_value={}):
        res=v.calculate_volumetric_weight(mask,z,f,f,cx,cy,'rice',plane,h,10,
                                        info['rim_center_3d'],info['plane_source'],.67)
    row={k:res[k] for k in ('weight_g','bulk_volume_cm3','below_floor_fraction','volume_above_cm3','cavity_volume_cm3','density_g_cm3')}
    row.update(depth_cm=h,source=source,sectors=sectors)
    row['passes_geometry']=bool(h and res['cavity_applied'] and res['weight_g_raw']>0 and res['below_floor_fraction']<=.5)
    return row

maps=np.load(CACHE/'dav_four_raw.npy')
assert maps.shape==(4,*mask.shape) and np.isfinite(maps).all() and np.min(maps)>0
scaled=[]
checks=[]
for k,z in enumerate(maps):
    s,cal=compute_container_scale(box,D*z[...,None],plate_circle=circle,food_masks=[mask],
                                   fx=f,fy=f,cx=cx,cy=cy,diameter_cm=20)
    assert cal["status"]=="success"
    scaled.append(z.astype(float)*s)
    checks.append(dict(rotation=90*k,scale=s,mass_g=measure(scaled[-1],False)['weight_g']))
avg=np.mean(scaled,axis=0)
runs={name:measure(z,narrow) for name,z,narrow in [
    ("baseline",scaled[0],False),("rim_only",scaled[0],True),
    ("fusion_only",avg,False),("both",avg,True)]}
report=dict(inputs=meta,diameter_cm=20,focal_35mm=23,checks=checks,runs=runs)
(out/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')
np.save(CACHE/'dav_four_mean_calibrated.npy',avg)
print(json.dumps(runs,indent=2))
