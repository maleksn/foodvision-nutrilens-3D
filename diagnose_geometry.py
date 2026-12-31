"""Independent diagnostic controls. Run from the project root after capture."""
import json
from pathlib import Path
import numpy as np
from unittest.mock import patch
import volume_integrator as v
from container_calibrator import compute_container_scale
from math import pi

OUT = Path('results/depth_diagnosis')
OUT.mkdir(exist_ok=True, parents=True)
CACHE = Path.home()/'nutri-run'/'diagnosis'
N = v.CAVITY_PROFILE_EXPONENT

def rays(shape, f):
    y,x = np.indices(shape)
    return np.stack([(x-shape[1]/2)/f,(y-shape[0]/2)/f,np.ones(shape)],axis=-1)

def floor_z(dirs, normal, offset, center, h):
    # Intersect each ray with the modeled dish by bisection, all distances in cm.
    q = dirs @ normal
    low = -offset/q
    high = low + h/q
    for _ in range(24):
        z = (low+high)/2
        depth = z*q+offset
        radial = dirs*z[...,None] - center - depth[...,None]*normal
        gap = h*np.maximum(0,1-(np.linalg.norm(radial,axis=-1)/10)**N)
        low, high = np.where(depth<gap,z,low),np.where(depth<gap,high,z)
    return (low+high)/2

def controls():
    # Vertical camera. Radius 10 cm. Parabolic food cap of height 1.8 cm
    # on a filled disk of radius 6 cm, known central dish depth 1.5 cm.
    F=420.
    P=21.
    H=1.5
    R=6.
    A=1.8
    D=rays((440,440),F)
    r=np.linalg.norm(D[:,:,:2],axis=-1)
    food=r*P<R
    z=floor_z(D,np.array([0.,0.,1.]),-P,np.array([0.,0.,P]),H)
    z[r*P>10]=P+2
    z[food]=2*(P-A)/(1+np.sqrt(1-4*A*(P-A)*(r[food]/R)**2))
    exact=pi*R**2*(A/2+H*(1-2/(N+2)*(R/10)**N))
    box=np.array([20,20,420,420])
    circle=(220,220,200)
    results={}
    for name,raw in [('ideal',z),('times_five',z*5),('plus_84cm',z+84)]:
        cloud=D*raw[...,None]/100
        s,meta=compute_container_scale(box,cloud,plate_circle=circle,food_masks=[food],
                                       fx=F,fy=F,cx=220,cy=220,diameter_cm=20)
        assert meta['status']=='success'
        cloud*=s
        plane,info=v.fit_global_container_plane(box,cloud,[food],circle,True)
        h,source,_=v.estimate_cavity(cloud,[food],plane,info,10)
        result=v.calculate_volumetric_weight(food,cloud[:,:,2],F,F,220,220,'rice',
                  plane,h,10,info['rim_center_3d'],info['plane_source'],.67)
        results[name]=dict(scale=s,depth_cm=h,volume=result['bulk_volume_cm3'],true_volume=exact,
                   error_pct=100*(result['bulk_volume_cm3']/exact-1))
    for key,band in [('known_plane',None),('inner_band',(.98,.995))]:
        cloud=D*z[...,None]/100
        if band is None:
            plane=(np.array([0.,0.,1.]),-P/100)
        else:
            from container_calibrator import fit_plane_ransac_svd
            plane,_=fit_plane_ransac_svd(cloud[(r*P>10*band[0])&(r*P<10*band[1])],inlier_thresh=.004)
        center=np.array([0.,0.,-plane[1]/plane[0][2]])
        info=dict(plane_source='rim_annulus',rim_center_3d=center)
        h,_,_=v.estimate_cavity(cloud,[food],plane,info,10)
        res=v.calculate_volumetric_weight(food,cloud[:,:,2],F,F,220,220,'rice',
                   plane,h,10,center,'rim_annulus',.67)
        results[key]=dict(depth_cm=h,volume=res['bulk_volume_cm3'],true_volume=exact,
                          error_pct=100*(res['bulk_volume_cm3']/exact-1))
    return results

def inspect(model):
    a=np.load(CACHE/(model+'.npz'))
    raw=json.loads((CACHE/(model+'.json')).read_text())
    original=json.loads(Path('results/depth_comparison',model+'.json').read_text())
    # The historical runner now passes 0.67 explicitly, preserving the original experiment.
    for a_item,b_item in zip(raw['items'],original['items'],strict=True):
        assert {k:value for k,value in a_item.items() if k!='density_source'} == {
            k:value for k,value in b_item.items() if k!='density_source'}
    assert {k:v for k,v in raw['calibration'].items() if k!='method'} == {
        k:v for k,v in original['calibration'].items() if k!='method'}
    f=raw['experiment']['fx_px']
    z=a['z']*100
    m=a['mask']
    n=a['n']
    d=float(a['d'])*100
    c=a['center']*100
    h=raw['calibration']['cavity_depth_cm']
    D=rays(m.shape,f)
    zf=floor_z(D[m],n,d,c,h)
    # Independent full-frustum integration up to the curved dish.
    vol=np.maximum(zf**3-z[m]**3,0).sum()/(3*f*f)
    offset=-(z*(D@n)+d)
    x,y,r=a['circle']
    yy,xx=np.indices(z.shape)
    rad=np.hypot(xx-x,yy-y)/r
    rim=(rad>.98)&(rad<.995)&~m
    # Specifically test narrow inner rim vs production annulus, refit plane.
    cloud=D*z[...,None]/100
    from container_calibrator import fit_plane_ransac_svd
    plane,_=fit_plane_ransac_svd(cloud[rim],inlier_thresh=.004)
    ray=D[round(y),round(x)]
    center=ray*(-plane[1]/(plane[0]@ray))
    info={'plane_source':'rim_annulus','rim_center_3d':center}
    fitted,_,_=v.estimate_cavity(cloud,[m],plane,info,10)
    narrow=v.calculate_volumetric_weight(m,z/100,f,f,z.shape[1]/2,z.shape[0]/2,'rice',plane,
                 fitted,10,center,'rim_annulus',.67)
    line=[]
    for x0 in range(-400,401,5):
        idx=np.s_[round(y)-5:round(y)+6,round(x)+x0-2:round(x)+x0+3]
        ray=D[round(y),round(x)+x0]
        r0=np.linalg.norm(ray*(-d/(ray@n))-c)
        line.append([x0, float(np.median(offset[idx])),float(m[idx].mean()),-h*max(0,1-(r0/10)**N)])
    np.savetxt(OUT/(model+'.csv'),line,delimiter=',',header='offset_px,surface_above_rim_cm,food_fraction,modeled_floor_cm',comments='')
    return dict(center_mask_coverage=float(m[rad<.5].mean()),raw_mass_g=raw['total_meal']['weight_g'],depth_cm=h,
        median_above_rim_cm=np.median(offset[m]),percent_above_rim=100*np.mean(offset[m]>0),
        center_above_rim_cm=np.median(offset[(rad<.25)&m]),
        visible_inner_plate_above_rim_cm=np.median(offset[(rad>.60)&(rad<.72)&~m]),
        exact_ray_g=vol*.67,narrow_rim_depth_cm=fitted,narrow_rim_g=narrow['weight_g'] if fitted else None,
        projected_thickness_cm=raw['items'][0]['bulk_volume_cm3']/raw['items'][0]['contact_area_cm2'])

if __name__=='__main__':
    with patch.object(v,'calculate_macros',return_value={}):
        result={'controls':controls(),'rice':{key:inspect(key) for key in ['metric3d','dav2','moge2']}}
    data=json.dumps(result,indent=2)
    print(data)
    (OUT/'diagnostics.json').write_text(data+'\n')
