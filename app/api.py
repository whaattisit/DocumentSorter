import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.clusters import suggest_new_folders
from app.predictor import file_to_text
from app.sorter import REVIEW, get_files, get_folders, make_plan, move_files, undo

# папка, которую разбираем; в Docker это /data
ROOT = Path(os.getenv("SORT_DIR", "/data")).expanduser()
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="File sorter")


class Item(BaseModel):
    file: str
    folder: str


class Files(BaseModel):
    files: list[str]
    lang: str = "ru"


class Folders(BaseModel):
    names: list[str]


def check_root():
    if not ROOT.is_dir():
        raise HTTPException(400, "no_root")  # страница сама переводит ошибку


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/plan")
def plan():
    check_root()
    if get_folders(ROOT):
        items = make_plan(ROOT)
    else:  # папок ещё нет: все файлы в Needs review, папки предложит кластеризация
        items = [{"file": p.name, "folder": REVIEW, "top": []} for p in get_files(ROOT)]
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


@app.post("/api/suggest")
def suggest(body: Files):
    # группируем похожие файлы и придумываем название для каждой группы
    check_root()
    return {"groups": suggest_new_folders(ROOT, body.files, body.lang)}


@app.post("/api/folders")
def create_folders(body: Folders):
    check_root()
    created = []
    for name in body.names:
        name = Path(name.strip()).name  # только имя, без путей
        if name in ("", ".", "..") or name.startswith(".") or len(name) > 60:
            continue
        if not (ROOT / name).exists():  # уже существующую папку не считаем
            (ROOT / name).mkdir()
            created.append(name)
    return {"created": created}


# браузер сам показывает только картинки и PDF; html и svg не отдаём, в них может быть код
PREVIEW_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                 ".webp": "image/webp", ".bmp": "image/bmp", ".pdf": "application/pdf"}


def find_file(name):
    path = ROOT / Path(name).name  # только файлы из самой папки
    if not path.is_file() or path.name.startswith("."):
        raise HTTPException(404, "not_found")
    return path


@app.get("/api/preview")
def preview(name: str):
    check_root()
    path = find_file(name)
    media = PREVIEW_TYPES.get(path.suffix.lower())
    if media is None:
        raise HTTPException(415, "no_preview")
    return FileResponse(path, media_type=media, content_disposition_type="inline")


@app.get("/api/text")
def text(name: str):
    # тот же текст, который видит модель: имя файла и, если нужно, текст из файла
    check_root()
    return {"text": file_to_text(find_file(name))}
