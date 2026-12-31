"""Keep the segmentation, camera, and rim fixed. Rotate RGB, undo rotation on depth."""
from diagnose_geometry import *
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import torch

folder=CACHE.parent/'dav2'
proc=AutoImageProcessor.from_pretrained(folder)
net=AutoModelForDepthEstimation.from_pretrained(folder).to('cuda').eval()
rgb=np.asarray(Image.open('assets/step1_input_rice.jpg').convert('RGB'))
a=np.load(CACHE/'dav2.npz')
meta=json.loads((CACHE/'dav2.json').read_text())
f=meta['experiment']['fx_px']
mask=a['mask']
circle=a['circle']
box=a['box']
D=rays(mask.shape,f)
cx,cy=mask.shape[1]/2,mask.shape[0]/2
rows=[]
with torch.inference_mode(),patch.object(v,'calculate_macros',return_value={}):
    for k in range(4):
        image=np.rot90(rgb,k).copy()
        inputs=proc(images=image,return_tensors='pt').to('cuda')
        pred=net(**inputs).predicted_depth
        z=torch.nn.functional.interpolate(pred[:,None],size=image.shape[:2],mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        z=np.rot90(z,-k).copy()
        s,cal=compute_container_scale(box,D*z[...,None],plate_circle=circle,food_masks=[mask],fx=f,fy=f,cx=cx,cy=cy,diameter_cm=20)
        row=dict(degrees_ccw=90*k,scale=s,calibration=cal["status"])
        if cal['status']=='success':
            cloud=D*z[...,None]*s
            plane,info=v.fit_global_container_plane(box,cloud,[mask],circle,True)
            h,_,_=v.estimate_cavity(cloud,[mask],plane,info,10)
            res=v.calculate_volumetric_weight(mask,z*s,f,f,cx,cy,'rice',plane,h,10,info['rim_center_3d'],'rim_annulus',.67)
            row.update(depth_cm=h,raw_mass_g=res['weight_g'],below_floor=res['below_floor_fraction'])
        print(row)
        rows.append(row)
(OUT/'rotation.json').write_text(json.dumps(rows,indent=2)+'\n')
