# Проверяем, помогает ли текст из файла найти правильную папку.
# A - имя + расширение
# B - имя + расширение + текст файла
# C - имя + расширение + чужой текст (для контроля)
# D - отдельный вектор для имени и для текста, складываем с весом (--weighted)
# hit@k - есть ли среди k самых похожих файлов файл из той же папки

import argparse
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SKIP = (".app/", "flutter 2/")  # эти папки не читали
TEXT_CHARS = 500
N_SHUFFLES = 10
SEED = 42
WEIGHTS = [round(w * 0.1, 1) for w in range(11)]  # вес имени, остальное у текста


def merge_copies(df):
    # "Web-Dev-main" и "Web-Dev-main-3" это копии одной папки, считаем их одной
    pattern = r"(\s\(\d+\)|[\s\-]\d+)$"
    parts = df["original_folder"].str.split("/", n=2)
    top = parts.str[1].fillna("")
    base = top.str.replace(pattern, "", regex=True)
    groups = pd.DataFrame({"who": df["contributor"], "top": top, "base": base}).drop_duplicates()
    copies = groups.groupby(["who", "base"])["top"].transform("nunique") > 1
    groups = groups[copies & (groups["base"] != "")]
    rename = {(w, t): b for w, t, b in zip(groups["who"], groups["top"], groups["base"])}
    for b, g in groups.groupby("base"):
        print(f"  объединили: {', '.join(sorted(g['top']))}")
    new_top = [rename.get((w, t), t) for w, t in zip(df["contributor"], top)]
    return ["/".join([p[0], t] + p[2:]) if len(p) > 1 else p[0] for p, t in zip(parts, new_top)]


CODE_LINE = re.compile(
    r"^\s*(import |from \S+ import|#include|using |package |require\(|export |"
    r"//|/\*|\*|<!--|copyright|license|spdx)", re.IGNORECASE)


def clean_text(text):
    # убираем то, что есть почти в каждом файле и ничего не говорит о теме
    text = re.sub(r"<[^>]+>", " ", text)            # html-теги
    text = re.sub(r"&\w+;|https?://\S+", " ", text)   # &nbsp; и ссылки
    lines = [line for line in text.splitlines() if not CODE_LINE.match(line)]
    text = " ".join(lines)
    text = re.sub(r"([a-zа-яё])([A-ZА-ЯЁ])", r"\1 \2", text)  # camelCase -> camel case
    text = text.replace("_", " ")
    # оставляем только слова из 3+ букв, без смеси латиницы и кириллицы (мусор OCR)
    words = re.findall(r"[^\W\d_]{3,}", text)
    words = [w for w in words if not (re.search(r"[a-zA-Z]", w) and re.search(r"[а-яёА-ЯЁәғқңөұүһі]", w))]
    return " ".join(words).lower()


def clean_name(name):
    # такая же очистка, как в customdata.py
    name = name.lower().rsplit(".", 1)[0]
    name = re.sub(r"[\d\-–—_()\[\]{}<>\"'«»“”„,.]", "", name)
    return re.sub(r"\s+", " ", name).strip()


@lru_cache(maxsize=1)
def load_model():
    from transformers import AutoModel, AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME), AutoModel.from_pretrained(MODEL_NAME).eval()


def embed(texts, batch_size=64, max_length=128):
    import torch
    import torch.nn.functional as F
    tokenizer, model = load_model()
    result = []
    if "e5" in MODEL_NAME:  # модели e5 ждут такую приставку
        texts = ["query: " + t for t in texts]
    for i in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                           max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            output = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        mean = (output * mask).sum(dim=1) / mask.sum(dim=1)
        result.append(F.normalize(mean, dim=1))
    return torch.cat(result).numpy()


def hits(emb, folders, queries, k):
    scores = emb[queries] @ emb.T
    scores[np.arange(len(queries)), queries] = -2  # сам файл не считаем
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return (folders[top] == folders[queries][:, None]).any(axis=1)


def main():
    global MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--model", default=MODEL_NAME, help="какую модель взять с Hugging Face")
    ap.add_argument("--clean-text", action="store_true", help="почистить текст перед сравнением")
    ap.add_argument("--weighted", action="store_true", help="подобрать вес имени и текста (D)")
    ap.add_argument("--merge-copies", action="store_true", help="считать копии папок одной папкой")
    args = ap.parse_args()
    MODEL_NAME = args.model
    print("Модель:", MODEL_NAME)

    df = pd.concat([pd.read_csv(p, keep_default_na=False) for p in args.csv], ignore_index=True)
    df = df[~df["original_folder"].map(lambda f: any(s in f + "/" for s in SKIP))].reset_index(drop=True)
    if args.merge_copies:
        df["original_folder"] = merge_copies(df)
        # одинаковые файлы из копий папок оставляем по одному, иначе модель просто находит копию
        before = len(df)
        df = df.drop_duplicates(["contributor", "original_folder", "file_name", "contents"]).reset_index(drop=True)
        print(f"  убрали одинаковых файлов: {before - len(df)}")
    folder_names = df["original_folder"]
    folders = (df["contributor"] + ":" + pd.Series(folder_names)).to_numpy(dtype=object)

    name_ext = (df["file_name"].map(clean_name) + " " + df["extension"]).str.strip()
    if args.clean_text:
        df["contents"] = df["contents"].map(clean_text)
        print("  текст почищен")
    has_text = np.flatnonzero((df["contents"] != "").to_numpy())
    names, texts = name_ext.to_numpy()[has_text], df["contents"].str[:TEXT_CHARS].to_numpy()[has_text]

    sizes = pd.Series(folders).map(pd.Series(folders).value_counts()).to_numpy()
    usable = (df["content_status"] == "ok").to_numpy() & (sizes >= 2)
    queries = np.flatnonzero(usable)
    if len(queries) == 0:
        raise SystemExit("Нет файлов для проверки")
    mixed = df["original_folder"].isin(["Downloads", "Desktop", "Documents"]).to_numpy()[queries]
    print(f"Всего файлов в поиске: {len(df)} | проверяем: {len(queries)}")

    emb_a = embed(name_ext.tolist())

    def add_text(some_texts):
        emb = emb_a.copy()
        emb[has_text] = embed([f"{n} {t}".strip() for n, t in zip(names, some_texts)])
        return emb

    emb_b = add_text(texts)
    rng = np.random.default_rng(SEED)
    controls = [add_text(rng.permutation(texts)) for _ in range(N_SHUFFLES)]

    for title, part in [("Все проверяемые файлы", np.ones(len(queries), bool)),
                        ("Без общих папок (Downloads, Desktop, Documents)", ~mixed)]:
        if not part.any():
            continue
        print(f"\n{title}: {part.sum()}")
        for k in (1, 5):
            a, b = hits(emb_a, folders, queries, k)[part], hits(emb_b, folders, queries, k)[part]
            c = np.mean([hits(e, folders, queries, k)[part].mean() for e in controls])
            print(f"  hit@{k}:  A имя {a.mean():.1%}  |  B свой текст {b.mean():.1%}  |  C чужой текст {c:.1%}"
                  f"  |  B против A: лучше {(~a & b).sum()}, хуже {(a & ~b).sum()}")


    if args.weighted:
        weighted(df, has_text, emb_a, emb_b, folders, queries)


def weighted(df, has_text, emb_a, emb_b, folders, queries):
    # текст отдельно, длиннее, чем при склейке
    emb_t = embed(df["contents"].to_numpy()[has_text].tolist(), max_length=256)

    def mix(w):
        # у файлов без текста остаётся только имя
        emb = emb_a.copy()
        part = w * emb_a[has_text] + (1 - w) * emb_t
        emb[has_text] = part / np.linalg.norm(part, axis=1, keepdims=True)
        return emb

    # половину файлов используем для подбора веса, на второй считаем итог
    rng = np.random.default_rng(SEED)
    order = rng.permutation(queries)
    val, test = order[:len(order) // 2], order[len(order) // 2:]

    scores = {w: (hits(mix(w), folders, val, 5).mean(), hits(mix(w), folders, val, 1).mean()) for w in WEIGHTS}
    best = max(WEIGHTS, key=lambda w: scores[w])
    print(f"\nПодбор веса на validation ({len(val)} файлов), hit@5 при весе имени:")
    print("  " + "  ".join(f"{w}: {scores[w][0]:.0%}" for w in WEIGHTS))
    print(f"  лучший вес имени: {best}")

    print(f"\nИтог на test ({len(test)} файлов):")
    for k in (1, 5):
        a, b, d = (hits(e, folders, test, k).mean() for e in (emb_a, emb_b, mix(best)))
        print(f"  hit@{k}:  A имя {a:.1%}  |  B склейка {b:.1%}  |  D с весом {d:.1%}")


if __name__ == "__main__":
    main()
