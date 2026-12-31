"""Estimate a circular dish profile independently from an empty reference photo."""
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from analysis_events import emit
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from container_calibrator import compute_container_scale, fit_plane_ransac_svd
from volume_integrator import estimate_cavity

MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
REVISION = "d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f"


class GeometryError(ValueError):
    pass


def load_depth(device):
    local = Path.home() / "nutri-run" / "dav2"
    source = os.getenv("DAV2_MODEL") or (str(local) if local.is_dir() else MODEL)
    options = {"revision": REVISION} if source == MODEL else {}
    processor = AutoImageProcessor.from_pretrained(source, **options)
    model = AutoModelForDepthEstimation.from_pretrained(source, **options)
    if model.config.depth_estimation_type != "metric":
        raise ValueError("The reference workflow requires metric depth.")
    return processor, model.to(device).eval()


def grid(rgb):
    h, w = rgb.shape[:2]
    scale = min(1., 1280 / max(h,w))
    return round(w*scale), round(h*scale)


def outline(im):
    b=cv2.threshold(cv2.GaussianBlur(im,(9,9),0),147,255,cv2.THRESH_BINARY)[1]
    b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    if not cv2.countNonZero(b):
        raise GeometryError('no_plate')
    c=max(cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    if len(c)<5:
        raise GeometryError('no_plate')
    (x,y),(w,h),_=cv2.fitEllipse(c)
    r=(w+h)/4
    # Refine with a robust fit of the strongest light-to-dark transitions near the rim.
    t=np.linspace(0,2*np.pi,720,endpoint=False)
    unit=np.stack([np.cos(t),np.sin(t)],axis=-1)
    smooth=cv2.GaussianBlur(im.astype(np.float32),(9,9),0)
    for _ in range(3):
        radii=np.arange(.84*r,1.12*r,1)
        xy=(np.array([x,y])+unit[:,None,:]*radii[None,:,None]).astype('float32')
        profiles=cv2.remap(smooth,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR)
        drop=profiles[:,:-6]-profiles[:,6:]
        edge=xy[np.arange(len(t)),np.argmax(drop,axis=1)+3]
        ok=(drop.max(axis=1)>40)&(abs(np.linalg.norm(edge-[x,y],axis=1)-r)<(.14 if _==0 else .04)*r)
        if ok.sum()<360:
            raise GeometryError('insufficient_rim')
        (x,y),(w,h),_=cv2.fitEllipse(edge[ok])
        r=(w+h)/4
    if r < 20 or min(x,y,im.shape[1]-x,im.shape[0]-y) < .97*r or min(w,h)<.8*max(w,h):
        raise GeometryError('incomplete_or_oblique_rim')
    return np.array([x,y,r]), edge[ok]


@torch.inference_mode()
def surface(rgb, masks, diameter, focal, network):
    processor, model = network
    W,H = grid(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    circle,_ = outline(cv2.resize(gray,(W,H),interpolation=cv2.INTER_AREA))
    x,y,r = circle
    box = np.array([x-r,y-r,x+r,y+r])
    f = focal * np.hypot(W,H)/np.hypot(36,24)
    yy,xx = np.indices((H,W))
    rays = np.stack([(xx-W/2)/f,(yy-H/2)/f,np.ones((H,W))],axis=-1)
    radius = np.hypot(xx-x,yy-y)/r
    masks = [cv2.resize(m.astype('uint8'),(W,H),interpolation=cv2.INTER_NEAREST)>0 for m in masks]
    if any(not m.any() or np.mean(radius[m]>1)>.1 for m in masks):
        raise GeometryError('food_outside_plate')
    union = np.logical_or.reduce(masks) if masks else np.zeros((H,W),bool)
    fused = np.zeros((H,W))
    scales = []
    role = "full" if masks else "empty"
    for k in range(4):
        emit("rotation", role, k)
        image = np.rot90(rgb,k).copy()
        inputs = processor(images=image,return_tensors='pt').to(model.device)
        pred = model(**inputs).predicted_depth
        depth = torch.nn.functional.interpolate(pred[:,None],size=image.shape[:2],
                    mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        z = cv2.resize(np.rot90(depth,-k).copy(),(W,H),interpolation=cv2.INTER_AREA)
        if not np.isfinite(z).all() or np.any(z<=0):
            raise GeometryError('invalid_metric_depth')
        s,cal = compute_container_scale(box,rays*z[...,None],plate_circle=circle,
            food_masks=[union],fx=f,fy=f,cx=W/2,cy=H/2,diameter_cm=diameter)
        if cal['status']!='success':
            raise GeometryError(cal['status'])
        scales.append(float(s))
        fused += z*s/4
        emit("view", role, k, z*s)
    cloud = rays*fused[...,None]
    band = (radius>.98)&(radius<.995)&~union
    if band.sum()<50:
        raise GeometryError('insufficient_rim')
    plane,_ = fit_plane_ransac_svd(cloud[band],inlier_thresh=.004)
    if plane is None:
        raise GeometryError('rim_fit_failed')
    n,d = plane
    ray = rays[round(y),round(x)]
    if ray@n<=0 or d>=0:
        raise GeometryError('invalid_rim_plane')
    info = dict(plane_source='rim_annulus',rim_center_3d=ray*(-d/(ray@n)))
    stats = dict(scales=scales,grid_px=[W,H],rim_px=circle.tolist(),focal_35mm=float(focal))
    emit("depth", role, fused)
    emit("rim", role, rgb, circle, band)
    if not masks:
        depth,source,sectors = estimate_cavity(cloud,[union],plane,info,diameter/2)
        if depth is None or not np.isfinite(depth):
            raise GeometryError(source)
        return depth,sectors,stats
    return fused,masks,plane,info,float(f),stats
