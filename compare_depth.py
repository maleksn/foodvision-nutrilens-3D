"""Controlled rice comparison. The reference weight is only used by the separate scoring step."""
import asyncio
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from benchmark import run
import main
import numpy as np
import torch

ROOT = Path.home() / "nutri-run"
OUT = Path("results/depth_comparison")
IMAGE = "assets/step1_input_rice.jpg"
RECIPE = "recipe.rice.json"


def checked(path, checksum):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    if h.hexdigest() != checksum:
        raise ValueError(f"Incomplete or different checkpoint: {path}")
    return path


@torch.inference_mode()
def alternative(name, rgb, fx):
    if name == 'dav2':
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        folder = ROOT / 'dav2'
        checked(folder / 'model.safetensors', '04d3295ff4f9cbee72b8998a85930fe870b45ba4431e7af47415fbded02388ca')
        proc = AutoImageProcessor.from_pretrained(folder)
        model = AutoModelForDepthEstimation.from_pretrained(folder).to(main.DEVICE).eval()
        assert model.config.depth_estimation_type == "metric"
        pred = model(**proc(images=rgb, return_tensors='pt').to(main.DEVICE))
        z = torch.nn.functional.interpolate(pred.predicted_depth[:, None],
                size=rgb.shape[:2], mode='bicubic', align_corners=False)[0, 0]
    elif name == 'moge2':
        from moge.model.v2 import MoGeModel
        path = checked(ROOT / 'moge2.pt', '3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5')
        model = MoGeModel.from_pretrained(str(path)).to(main.DEVICE).eval()
        image = torch.from_numpy(rgb).permute(2, 0, 1).to(main.DEVICE).float() / 255
        hfov = math.degrees(2 * math.atan(rgb.shape[1] / (2 * fx)))
        z = model.infer(image, fov_x=hfov, use_fp16=False)['depth']
    else:
        raise ValueError(name)
    return np.nan_to_num(z.cpu().numpy(), nan=0., posinf=0., neginf=0.)


async def evaluate(name):
    original_depth = main.predict_depth
    original_circle = main.detect_plate_circle
    original_fit = main.fit_global_container_plane
    info = {'model': name, 'image_sha256': hashlib.sha256(Path(IMAGE).read_bytes()).hexdigest()}

    def depth(rgb, fx, fy, cx, cy, models):
        info['fx_px'] = fx
        z = (original_depth(rgb, fx, fy, cx, cy, models) if name == 'metric3d'
             else alternative(name, rgb, fx))
        assert z.shape == rgb.shape[:2]
        info['valid_depth_fraction'] = float((z > 0).mean())
        return z

    def circle(*args, **kwargs):
        c = original_circle(*args, **kwargs)
        info['rim_candidate'] = list(map(float, c)) if c is not None else None
        return c

    def fit(box, points, masks, **kw):
        info['mask_sha256'] = hashlib.sha256(np.asarray(masks).tobytes()).hexdigest()
        return original_fit(box, points, masks, **kw)

    if name != 'metric3d':
        main.models['metric3d'] = None  # bypass loading the unused model
    with patch.object(main, 'predict_depth', depth), patch.object(main, 'detect_plate_circle', circle), patch.object(main, 'fit_global_container_plane', fit):
        result = await run(IMAGE, RECIPE, 23., 20., .67)
    if 'annotated_image_path' in result:
        dest = OUT / (name + '.jpg')
        shutil.copyfile(result['annotated_image_path'], dest)
        result['annotated_image_path'] = str(dest)
    result['experiment'] = info
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(name, result['status'], result.get('total_meal'))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for key in sys.argv[1:] or ['metric3d', 'moge2', 'dav2']:
        asyncio.run(evaluate(key))
