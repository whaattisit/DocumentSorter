import argparse
import json
import os
import shutil
from pathlib import Path

from app.predictor import MODEL_NAMES

# пороги подобраны на sorter-test: у ансамбля баллы ниже, поэтому и пороги ниже
# можно поменять через переменные окружения
ENSEMBLE = len(MODEL_NAMES) > 1
MIN_SCORE = float(os.getenv("MIN_SCORE", 0.30 if ENSEMBLE else 0.35))    # если меньше, модель не уверена
MIN_MARGIN = float(os.getenv("MIN_MARGIN", 0.05 if ENSEMBLE else 0.10))  # отрыв лучшей папки от второй
FOLDER_FILES = int(os.getenv("FOLDER_FILES", 50))  # сколько файлов папки учитывать, 0 = только название
REVIEW = "Needs review"
LOG = ".sorter_log.json"  # нужен для отмены


# по этим файлам видно, что папка это проект или программа, а не тема
PROJECT_FILES = {".git", "package.json", "pubspec.yaml", "pyproject.toml", "setup.py", "requirements.txt",
                 "Cargo.toml", "build.gradle", "go.mod", "CMakeLists.txt", "Podfile", "manage.py"}
APP_ENDINGS = (".app", ".framework", ".xcodeproj", ".rtfd", ".bundle")


DOC_EXT = {"pdf", "doc", "docx", "ppt", "pptx", "xls", "xlsx", "txt", "md", "rtf", "odt",
           "png", "jpg", "jpeg", "heic", "webp", "html", "ipynb", "csv", "zip"}


def is_project(path):
    if path.name.lower().endswith(APP_ENDINGS):
        return True
    if any((path / name).exists() or any(path.glob(f"*{name}")) for name in PROJECT_FILES | {".xcodeproj", "project.godot"}):
        return True
    # если внутри почти нет документов (шрифты, код, программы), это не тема
    files = [p for _, p in zip(range(200), path.rglob("*")) if p.is_file() and not p.name.startswith(".")]
    docs = [p for p in files if p.suffix.lower().lstrip(".") in DOC_EXT]
    return len(files) >= 5 and len(docs) < 0.3 * len(files)

SKIP_DIRS = {"node_modules", "venv", "__pycache__"}  # служебные папки

def get_folders(root):
    # проекты тоже участвуют, программы и служебные папки нет
    return sorted(p.name for p in Path(root).iterdir()
                  if p.is_dir() and not p.name.startswith(".") and p.name != REVIEW
                  and p.name not in SKIP_DIRS and not p.name.lower().endswith(APP_ENDINGS))

def get_files(root):
    # берём только файлы, которые лежат прямо в папке
    return sorted(p for p in Path(root).iterdir() if p.is_file() and not p.name.startswith("."))

def free_path(path):
    # если такой файл уже есть, добавляем номер: lab3 (1).pdf
    new, n = path, 1
    while new.exists():
        new = path.with_name(f"{path.stem} ({n}){path.suffix}")
        n += 1
    return new


def move_files(root, plan):
    root = Path(root)
    moved = []
    for item in plan:
        # только имена, чтобы нельзя было выйти за пределы папки
        source = root / Path(item["file"]).name
        name = Path(item["folder"]).name
        if not source.is_file() or name in ("", ".."):
            continue
        folder = root / name
        folder.mkdir(exist_ok=True)
        target = free_path(folder / source.name)
        shutil.move(source, target)
        moved.append([source.name, str(target.relative_to(root))])
        (root / LOG).write_text(json.dumps(moved, ensure_ascii=False), encoding="utf-8")
    return moved


def undo(root):
    root = Path(root)
    log = root / LOG
    if not log.exists():
        return 0
    count = 0
    for name, target in json.loads(log.read_text(encoding="utf-8")):
        if (root / target).exists():
            shutil.move(root / target, free_path(root / name))
            count += 1
    log.write_text("[]", encoding="utf-8")
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="папка, которую нужно разобрать")
    ap.add_argument("--undo", action="store_true", help="вернуть файлы обратно")
    args = ap.parse_args()
    if not args.root.is_dir():
        ap.error(f"папка не найдена: {args.root}")

    if args.undo:
        print("Вернули файлов:", undo(args.root))
        return


if __name__ == "__main__":
    main()
