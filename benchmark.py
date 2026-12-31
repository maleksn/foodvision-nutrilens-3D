"""Reproduce the known-food experiment without supplying any reference weight."""
import argparse
import asyncio
import io
import json
import os
from pathlib import Path

os.environ["NUTRILENS_OFFLINE"] = "1"
from fastapi import UploadFile
from main import analyze_image


async def run(image, recipe, focal, diameter, density, container="salad_plate", empty_plate=None):
    ingredients = json.loads(Path(recipe).read_text(encoding="utf-8"))["ingredients"]
    result = await analyze_image(
        file=UploadFile(file=io.BytesIO(Path(image).read_bytes()), filename=Path(image).name),
        ingredients=json.dumps(ingredients), container_type=container,
        focal_length_35mm=focal, diameter_cm=diameter,
        bulk_density_g_cm3=density,
        empty_plate=UploadFile(file=io.BytesIO(Path(empty_plate).read_bytes()),
                               filename=Path(empty_plate).name) if empty_plate else None)
    if not isinstance(result, dict):
        raise ValueError(result.body.decode())
    result.pop("annotated_image_base64", None)
    result.pop("container_options", None)
    result["ingredients"] = ingredients
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="full_plate.jpg")
    parser.add_argument("--empty-plate")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--recipe", default="recipe.rice.json")
    parser.add_argument("--focal", type=float, default=23.)
    parser.add_argument("--diameter", type=float)
    parser.add_argument("--density", type=float)
    args = parser.parse_args()
    single = vars(args).pop("single")
    if single and args.empty_plate:
        parser.error("--single cannot take --empty-plate")
    if not single and not args.empty_plate:
        if args.image != "full_plate.jpg":
            parser.error("Supply --empty-plate or --single for your image")
        args.empty_plate = "empty_plate.jpg"
    if args.image == "full_plate.jpg" and args.diameter is None:
        args.diameter = 18.
    result = asyncio.run(run(**vars(args)))
    print(json.dumps(result, indent=2))
    if result["status"] != "success":
        raise SystemExit(2)
