import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.sorter import REVIEW, get_folders, make_plan, move_files, undo

# папка, которую разбираем; в Docker это /data
ROOT = Path(os.getenv("SORT_DIR", "/data")).expanduser()
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="File sorter")


class Item(BaseModel):
    file: str
    folder: str


def check_root():
    if not ROOT.is_dir():
        raise HTTPException(400, "no_root")  # страница сама переводит ошибку


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/plan")
def plan():
    check_root()
    try:
        items = make_plan(ROOT)
    except ValueError:  # нет ни одной папки
        raise HTTPException(400, "no_subfolders")
    return {"root": str(ROOT), "folders": get_folders(ROOT) + [REVIEW], "plan": items}


@app.post("/api/move")
def move(items: list[Item]):
    check_root()
    # пустая папка значит "не трогать этот файл"
    moved = move_files(ROOT, [i.model_dump() for i in items if i.folder])
    return {"moved": len(moved)}


@app.post("/api/undo")
def undo_last():
    check_root()
    return {"returned": undo(ROOT)}
