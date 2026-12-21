import argparse
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.content_extractor import anonymize, extract_content, needs_content  # noqa: E402


def find_child(parent: Path, name: str, names):
    # в CSV имя может быть скрыто (<NUM>, <NAME>), тогда ищем по маске
    exact = parent / name
    if exact.exists():
        return exact
    if "<" not in name or not parent.is_dir():
        return None
    target = unicodedata.normalize("NFC", name)
    hits = [p for p in parent.iterdir()
            if anonymize(unicodedata.normalize("NFC", p.name), names) == target]
    return hits[0] if len(hits) == 1 else None


def resolve(home: Path, folder: str, file_name: str, names):
    path = home
    for part in [*folder.split("/"), file_name]:
        path = find_child(path, part, names)
        if path is None:
            return None
    return path if path.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--home", type=Path, default=Path.home(), help="где лежат Downloads/Desktop/Documents")
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "contents")
    ap.add_argument("--mask-names", nargs="*", default=[], help="те же имена, что при сборе имён файлов")
    ap.add_argument("--skip", nargs="*", default=[".app/", "flutter 2/"],
                    help="не читать файлы из папок, в пути которых есть эти строки")
    ap.add_argument("--limit", type=int, help="обработать только N случайных файлов (для пробы)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, keep_default_na=False)
    skipped = df["original_folder"].map(lambda f: any(s in f + "/" for s in args.skip))
    df["content_needed"] = df["file_name"].map(needs_content)
    df["contents"] = df["content_source"] = ""
    df["content_status"] = "not_needed"
    df.loc[df["content_needed"] & skipped, "content_status"] = "skipped_folder"

    todo = df[df["content_needed"] & ~skipped]
    print(f"Всего файлов: {len(df)} | имя неинформативно: {df['content_needed'].sum()} | читаем: {len(todo)}")
    if args.limit:
        todo = todo.sample(min(args.limit, len(todo)), random_state=42)
        df.loc[df["content_needed"] & ~skipped, "content_status"] = "not_processed"

    for n, (idx, row) in enumerate(todo.iterrows(), 1):
        path = resolve(args.home, row["original_folder"], row["file_name"], args.mask_names)
        if path is None:
            df.at[idx, "content_status"] = "not_found"
        else:
            res = extract_content(path, args.mask_names)
            df.at[idx, "contents"] = res.text
            df.at[idx, "content_source"] = res.source
            df.at[idx, "content_status"] = res.status
        if n % 50 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}", flush=True)

    done = df.loc[todo.index]
    print("Статусы:  ", dict(Counter(s.split(":")[0] for s in done["content_status"])))
    print("Источники:", dict(Counter(s for s in done["content_source"] if s)))
    errors = Counter(s for s in done["content_status"] if s.startswith("error"))
    for err, n in errors.most_common(5):
        print(f"  {n}x {err}")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / args.csv.name.replace("filenames_", "contents_")
    if out.resolve() == args.csv.resolve():
        sys.exit("Выходной файл совпал с исходным, укажи другой --out")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Сохранено: {out}")
    print("Проверь CSV глазами и не заливай его в публичный репозиторий: внутри текст личных файлов.")


if __name__ == "__main__":
    main()
