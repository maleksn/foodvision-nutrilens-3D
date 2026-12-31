"""Single-user local NutriLens studio. Run on loopback only."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import io
import json
import os
from pathlib import Path
import shutil
import traceback
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from analysis_events import observer

os.environ["NUTRILENS_OFFLINE"]="1"
ROOT = Path(__file__).resolve().parent
RUNS = ROOT/"local_runs"
RUNS.mkdir(exist_ok=True)
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost"])
app.mount("/files",StaticFiles(directory=RUNS),name="files")
app.mount("/ui",StaticFiles(directory=ROOT/"ui"),name="ui")
pool = ThreadPoolExecutor(max_workers=1)
active = {}


@app.get("/")
def home():
    return FileResponse(ROOT/"ui"/"index.html")


@app.get("/sample/{kind}")
def sample(kind:str):
    if kind not in ("full","empty"):
        raise HTTPException(404)
    return FileResponse(ROOT/(kind+"_plate.jpg"))


def process(folder,state,full,empty):
    cfg=state["inputs"]
    try:
        state["step"]="loading"
        from PIL import Image,ImageOps
        from main import analyze_image
        from stage_gallery import recorder
        for data in (full,empty):
            if data:
                with Image.open(io.BytesIO(data)) as photo:
                    if photo.width*photo.height>25000000 or min(photo.size)<128:
                        raise ValueError("Use images between 128 px per side and 25 megapixels.")
                    photo.load()
                    if data is empty:
                        ImageOps.exif_transpose(photo).convert("RGB").save(folder/"empty.jpg",quality=94)
                        state["images"].append({"key":"empty"})
        if empty==full:
            raise ValueError("Choose two different images.")
        token=observer.set(recorder(folder,state))
        try:
            result=asyncio.run(analyze_image(
                file=UploadFile(file=io.BytesIO(full),filename="meal.jpg"),
                empty_plate=UploadFile(file=io.BytesIO(empty),filename="empty.jpg") if empty else None,
                ingredients=json.dumps(cfg["recipe"]),container_type="salad_plate",
                focal_length_35mm=cfg["focal"],diameter_cm=cfg["diameter"],
                bulk_density_g_cm3=cfg["density"]))
        finally:
            observer.reset(token)
        if not isinstance(result,dict):
            result=json.loads(result.body)
        result.pop("annotated_image_base64",None)
        result.pop("container_options",None)
        if "annotated_image_path" in result:
            shutil.move(result["annotated_image_path"],folder/"estimate.jpg")
            result["annotated_image_path"]="estimate.jpg"
            state["images"].insert(0,{"key":"estimate"})
        state["result"]=result
    except Exception as exc:
        traceback.print_exc()
        state["result"]={"status":"failed","message":str(exc)[:350]}
    finally:
        summary=dict(state,step="done")
        tmp=folder/"pending.json"
        tmp.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
        tmp.replace(folder/"report.json")
        state["step"]="done"


@app.post("/runs")
async def create(meal:UploadFile=File(...), reference:UploadFile|None=File(None),
                 model:str=Form(...),recipe:str=Form(...),diameter:float=Form(...),
                 focal:float|None=Form(None),density:float|None=Form(None)):
    if model not in ("dav2","metric3d") or (model=="dav2")!=(reference is not None):
        raise HTTPException(422,"Check the selected method and reference photo.")
    names=[s.strip() for s in recipe.split(",") if s.strip()]
    if not names or len(recipe)>500 or not 1<=diameter<=100 or (focal is not None and not 1<=focal<=500) or (density is not None and not 0<density<=10):
        raise HTTPException(422,"Check recipe, diameter, focal length and density.")
    async def read(file):
        data=await file.read(25*1024*1024+1)
        if not data or len(data)>25*1024*1024:
            raise HTTPException(422,"Each photo must be nonempty and at most 25 MB.")
        return data
    full=await read(meal)
    empty=await read(reference) if reference else None
    if any(s["step"]!="done" for s in active.values()):
        raise HTTPException(409,"An analysis is already running.")
    active.clear()
    key=datetime.now().strftime("%Y%m%d-%H%M%S-")+uuid.uuid4().hex[:6]
    folder=RUNS/key
    folder.mkdir()
    state=dict(id=key,created=datetime.now().isoformat(timespec="seconds"),step="queued",images=[],
               inputs=dict(model=model,diameter=diameter,focal=focal,density=density,recipe=names))
    active[key]=state
    pool.submit(process,folder,state,full,empty)
    return {"id":key}


@app.get("/runs")
async def history():
    rows=[]
    for path in sorted(RUNS.glob("*/report.json"),reverse=True):
        s=json.loads(path.read_text(encoding="utf8"))
        rows.append(dict(id=s["id"],created=s["created"],inputs=s["inputs"],
                         status=s["result"]["status"],total=s["result"].get("total_meal")))
    return dict(rows=rows,running=next((k for k,s in active.items() if s["step"]!="done"),None))


@app.get("/runs/{key}")
async def detail(key:str):
    if key in active:
        return active[key]
    if not key.replace("-","").isalnum():
        raise HTTPException(404)
    path=RUNS/key/"report.json"
    if not path.is_file():
        raise HTTPException(404)
    return json.loads(path.read_text(encoding="utf8"))
