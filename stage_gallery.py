"""Local run gallery. Loaded only by the desktop experiment launcher."""
import cv2
import numpy as np


def recorder(folder, state):
    def save(key, image, **details):
        path = folder / (key + ".jpg")
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError("Could not save analysis image")
        state["images"].append(dict(key=key, **details))

    def handle(event, *args):
        if event == "detecting":
            rgb, state["prompt"] = args
            state["step"] = "detecting"
            save("full", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        elif event == "boxes":
            rgb, boxes, labels, scores = args
            draw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            detections = []
            size = max(.5, draw.shape[1] / 1350)
            for box, name, score in zip(boxes, labels, scores):
                x,y,u,v = map(int, box)
                detections.append(dict(label=name, score=round(float(score),4), box=[x,y,u,v]))
                cv2.rectangle(draw,(x,y),(u,v),(34,214,252),max(2,round(size*3)))
                cv2.putText(draw,f"{name} {score:.2f}",(max(x,0), max(int(30*size),y-7)),
                            cv2.FONT_HERSHEY_SIMPLEX,size,(34,214,252),max(1,round(size*2)),cv2.LINE_AA)
            save("grounding",draw,detections=detections)
            state["step"]="segmenting"
        elif event == "masks":
            rgb, masks, labels = args
            draw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for i,(mask,label) in enumerate(zip(masks,labels)):
                color = [(165,205,35),(41,186,246),(230,133,171)][i%3]
                draw[mask] = .48*draw[mask]+.52*np.array(color)
                edges=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(draw,edges,-1,color,3)
                if not cv2.imwrite(str(folder/f"mask-{i+1}.png"),mask.astype('uint8')*255):
                    raise OSError("Could not write mask")
            save("segmentation",draw,labels=list(labels),pixels=[int(m.sum()) for m in masks])
            state["step"]="depth"
        elif event=="rotation":
            state["step"]=args[0]
            state["rotation"]=args[1]+1
        elif event in ("depth","view"):
            role,z=args[0],args[-1]
            key = role+"_depth" if event=="depth" else role+"_"+str(args[1]*90)
            valid=np.isfinite(z)&(z>0)
            if not valid.any():
                return
            lo,hi=np.percentile(z[valid],[1,99])
            intensity=np.clip((hi-np.where(valid,z,hi))/max(hi-lo,1e-8),0,1)
            draw=cv2.applyColorMap((255*intensity).astype('uint8'),cv2.COLORMAP_INFERNO)
            draw[~valid]=0
            save(key,draw,near_cm=round(float(lo)*100,2),far_cm=round(float(hi)*100,2))
        elif event=="rim":
            role,rgb,circle,band=args
            draw=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),band.shape[::-1])
            draw[band]=(128,245,33)
            x,y,r=map(round,circle)
            cv2.circle(draw,(x,y),r,(255,220,50),2)
            cv2.drawMarker(draw,(x,y),(255,220,50),cv2.MARKER_CROSS,24,2)
            save(role+"_rim",draw,radius_px=r,samples=int(band.sum()))
        elif event=="integrating":
            state["step"]="integrating"
    return handle
