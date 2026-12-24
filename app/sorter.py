import argparse
import json
import shutil
from pathlib import Path

from app.predictor import suggest_folders

MIN_MARGIN = 0.10  # отрыв лучшей папки от второй, подобран в finetune.ipynb
REVIEW = "Needs review"
LOG = ".sorter_log.json"  # нужен для отмены


def get_folders(root):
    return sorted(p.name for p in Path(root).iterdir()
                  if p.is_dir() and not p.name.startswith(".") and p.name != REVIEW)


def get_files(root):
    # берём только файлы, которые лежат прямо в папке
    return sorted(p for p in Path(root).iterdir() if p.is_file() and not p.name.startswith("."))


def make_plan(root):
    folders = get_folders(root)
    if not folders:
        raise ValueError("Сначала создайте хотя бы одну папку")
    plan = []
    for path in get_files(root):
        top = suggest_folders(path, folders)
        margin = top[0][1] - top[1][1] if len(top) > 1 else 1.0
        folder = top[0][0] if margin >= MIN_MARGIN else REVIEW
        plan.append({"file": path.name, "folder": folder, "top": top})
    return plan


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
    try:
        plan = make_plan(args.root)
    except ValueError as e:
        ap.error(str(e))
    for item in plan:
        print(f"{item['file']}  ->  {item['folder']}  {item['top']}")
    if plan and input("Разложить? (y/n) ").strip().lower() == "y":
        print("Переместили файлов:", len(move_files(args.root, plan)))


if __name__ == "__main__":
    main()
