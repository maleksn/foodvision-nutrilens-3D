"""Re-evaluate the same full-photo geometry with three dish depths, without a scale reading."""
from align_plate_pair import cache,out,cv2,np
from container_calibrator import fit_plane_ransac_svd
from diagnose_geometry import rays
from volume_integrator import calculate_volumetric_weight
from unittest.mock import patch
import json

prev=json.loads((out/'measurements.json').read_text())
assert (prev['diameter_cm'],prev['focal_equiv_mm'],prev['density'])==(18,23,.67)
x,y,r=np.load(cache/'alignment.npz')['full']
f=23*np.hypot(960,1280)/np.hypot(36,24)
D=rays((1280,960),f)
food=cv2.resize(np.load(cache/'food.npy').astype(np.uint8),(960,1280),interpolation=cv2.INTER_NEAREST)>0
maps=np.load(cache/'full.npy',mmap_mode='r')
z=np.zeros(food.shape)
assert len(maps)==len(prev['full']['scales'])==4
for raw,s in zip(maps,prev['full']['scales']):
    z+=cv2.resize(raw,(960,1280),interpolation=cv2.INTER_AREA)*s/4
yy,xx=np.indices(food.shape)
rad=np.hypot(xx-x,yy-y)/r
band=(rad>.98)&(rad<.995)&~food
plane,_=fit_plane_ransac_svd((D*z[...,None])[band],inlier_thresh=.004)
n,d=plane
ray=D[round(y),round(x)]
center=ray*(-d/(ray@n))
def run(h,rho=.67):
    with patch('volume_integrator.calculate_macros',return_value={}):
        a=calculate_volumetric_weight(food,z,f,f,480,640,'rice',plane,h,9.,center,'rim_annulus',rho)
    return dict(depth_cm=h,density=rho,volume_ml=a['weight_g_raw']/rho,
                grams=a['weight_g'],below_floor_fraction=a['below_floor_fraction'],
                above_ml=a['volume_above_cm3'])
rows=[run(prev['full']['depth_cm']),run(3.),run(prev['empty']['depth_cm'])]
for row,key in [(rows[0],'full_only'),(rows[2],'empty_depth_same_profile')]:
    assert row['grams']==prev[key]['weight_g'] and round(row['volume_ml'],1)==prev[key]['bulk_volume_cm3']
res=dict(same_density=rows,density_sensitivity=[run(3.,rho) for rho in (.6,.7,.8,.9)])
folder=out/'measured_depth'
folder.mkdir(exist_ok=True)
(folder/'predictions.json').write_text(json.dumps(res,indent=2)+'\n')
print(rows,[(a['density'],a['grams']) for a in res['density_sensitivity']])
