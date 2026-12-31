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
maps=[]
with torch.inference_mode(),patch.object(v,'calculate_macros',return_value={}):
    for k in range(4):
        image=np.rot90(rgb,k).copy()
        inputs=proc(images=image,return_tensors='pt').to('cuda')
        pred=net(**inputs).predicted_depth
        z=torch.nn.functional.interpolate(pred[:,None],size=image.shape[:2],mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        z=np.rot90(z,-k).copy()
        maps.append(z)
        print(k, z.shape)
np.save(CACHE/'dav_four_raw.npy',np.stack(maps))
