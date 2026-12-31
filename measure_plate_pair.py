"""Estimate first, score separately. No scale readings enter this program."""
import argparse,json
from align_plate_pair import cache,out,cv2,np
from container_calibrator import compute_container_scale,fit_plane_ransac_svd
from diagnose_geometry import rays
from volume_integrator import estimate_cavity,calculate_volumetric_weight
from unittest.mock import patch

parser=argparse.ArgumentParser()
parser.add_argument('--diameter',type=float,default=18.)
parser.add_argument('--focal',type=float,default=23.)
args=parser.parse_args()
diam=args.diameter
align=np.load(cache/'alignment.npz')
f=args.focal*np.hypot(960,1280)/np.hypot(36,24)
D=rays((1280,960),f)
yy,xx=np.indices(D.shape[:2])
food=cv2.resize(np.load(cache/'food.npy').astype(np.uint8),(960,1280),interpolation=cv2.INTER_NEAREST)>0
rho=.67
def fitted(name):
    x,y,r=align[name]
    rad=np.hypot(xx-x,yy-y)/r
    m=food if name=='full' else np.zeros_like(food)
    box=np.array([x-r,y-r,x+r,y+r])
    maps=np.load(cache/(name+'.npy'),mmap_mode='r')
    fused=np.zeros_like(rad)
    scales=[]
    for raw in maps:
        z=cv2.resize(raw,(960,1280),interpolation=cv2.INTER_AREA)
        s,cal=compute_container_scale(box,D*z[...,None],plate_circle=(x,y,r),
             food_masks=[m],fx=f,fy=f,cx=480,cy=640,diameter_cm=diam)
        if cal['status']!='success':raise ValueError(cal)
        scales.append(float(s))
        fused+=z*s/len(maps)
    cloud=D*fused[...,None]
    band=(rad>.98)&(rad<.995)&~m
    plane,_=fit_plane_ransac_svd(cloud[band],inlier_thresh=.004)
    n,d=plane
    ray=D[round(y),round(x)]
    info=dict(plane_source='rim_annulus',rim_center_3d=ray*(-d/(ray@n)))
    depth,source,sectors=estimate_cavity(cloud,[m],plane,info,diam/2)
    return dict(z=fused,plane=plane,info=info,rad=rad,offset=(cloud@n+d)*100,
        data=dict(scales=scales,depth_cm=depth,source=source,sectors=sectors))
full=fitted('full')
empty=fitted('empty')
n,d=full['plane']
q=D[food]@n
P=-100*d/q
Z=full['z'][food]*100
area=P**2/(f*f*q)
above=np.sum((P**3-np.minimum(P,Z)**3)/(3*f*f))
def analytic(h):
    if h is None:return None
    with patch('volume_integrator.calculate_macros',return_value={}):
        a=calculate_volumetric_weight(food,full['z'],f,f,480,640,'rice',full['plane'],h,
             diam/2,full['info']['rim_center_3d'],'rim_annulus',rho)
    return {k:a[k] for k in ['weight_g','bulk_volume_cm3','below_floor_fraction','volume_above_cm3']}
floor=cv2.warpAffine(empty['offset'],align['T'],(960,1280),flags=cv2.INTER_LINEAR)
gap=full['offset'][food]
below=np.maximum(0,floor[food]-np.maximum(0,gap))
volume=above+np.sum(area*below)
exposed=(full['rad']<.85)&~cv2.dilate(food.astype('uint8'),np.ones((17,17),np.uint8)).astype(bool)
diff=floor-full['offset']
record=dict(diameter_cm=diam,focal_equiv_mm=args.focal,density=rho,
    rotation_deg=float(np.degrees(align['angle'])),outline_iou=float(align['iou']),
    matches=int(align['inliers']),area_cm2=float(area.sum()),food_outside=float((full['rad'][food]>1).mean()),
    full=full['data'],empty=empty['data'],
    full_only=analytic(full['data']['depth_cm']),
    empty_depth_same_profile=analytic(empty['data']['depth_cm']),
    paired=dict(weight_g=round(float(volume*rho),1),bulk_volume_cm3=round(float(volume),1),
      below_floor_fraction=float((diff[food]<0).mean()),volume_above_cm3=float(above),
      exposed_plate_median_absolute_disagreement_cm=float(np.median(abs(diff[exposed]))),
      exposed_plate_signed_median_cm=float(np.median(diff[exposed]))))
print(json.dumps(record,indent=2))
(out/'measurements.json').write_text(json.dumps(record,indent=2)+'\n')
