import main as m, torch, numpy as np, json
from PIL import Image
from pathlib import Path
from transformers import AutoImageProcessor,AutoModelForDepthEstimation
folder=Path.home()/'nutri-run'
cache=folder/'pair'
cache.mkdir(exist_ok=True)
m.models["metric3d"]=None
models=m.get_models()
im=Image.open("full_plate.jpg").convert("RGB")
labels=json.loads(Path("recipe.rice.json").read_text())['ingredients']
prompt=" . ".join(labels)+" . plate . bowl . container ."
inputs=models["dino_proc"](images=im,text=prompt,return_tensors="pt")
with torch.inference_mode():
 out=models["dino"](**inputs)
 detections=models["dino_proc"].post_process_grounded_object_detection(out,inputs.input_ids,threshold=m.BOX_THRESHOLD,target_sizes=[im.size[::-1]])[0]
 boxes,foods,scores,*_=m.detect_container_boxes(detections['boxes'].numpy(),detections['text_labels'],detections['scores'].numpy(),im.size[::-1])
 print(boxes,foods,scores)
 if len(boxes):
    models['sam2'].set_image(np.asarray(im))
    masks=models['sam2'].predict(box=boxes,multimask_output=False)[0]
    mask=np.any(masks.reshape((-1,im.height,im.width))>0,axis=0)
    np.save(cache/'food.npy',mask)
    Image.fromarray((mask*255).astype('uint8')).resize((384,512)).save('results/pair_mask.png')
 proc=AutoImageProcessor.from_pretrained(folder/'dav2')
 net=AutoModelForDepthEstimation.from_pretrained(folder/'dav2').to('cuda').eval()
 for name in ['full','empty']:
    rgb=np.array(Image.open(name+'_plate.jpg').convert('RGB'))
    maps=[]
    for k in range(4):
        image=np.rot90(rgb,k).copy()
        inputs=proc(images=image,return_tensors='pt').to('cuda')
        pred=net(**inputs).predicted_depth
        z=torch.nn.functional.interpolate(pred[:,None],size=image.shape[:2],mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        maps.append(np.rot90(z,-k).copy())
        print(name,k)
    np.save(cache/(name+'.npy'),np.stack(maps))
