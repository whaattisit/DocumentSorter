# Проверяем, помогает ли текст из файла найти правильную папку.
# A - имя + расширение
# B - имя + расширение + текст файла
# C - имя + расширение + чужой текст (для контроля)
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


def clean_name(name):
    # такая же очистка, как в customdata.py
    name = name.lower().rsplit(".", 1)[0]
    name = re.sub(r"[\d\-–—_()\[\]{}<>\"'«»“”„,.]", "", name)
    return re.sub(r"\s+", " ", name).strip()


@lru_cache(maxsize=1)
def load_model():
    from transformers import AutoModel, AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME), AutoModel.from_pretrained(MODEL_NAME).eval()


def embed(texts, batch_size=64):
    import torch
    import torch.nn.functional as F
    tokenizer, model = load_model()
    result = []
    for i in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                           max_length=128, return_tensors="pt")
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
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path, nargs="+")
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(p, keep_default_na=False) for p in args.csv], ignore_index=True)
    df = df[~df["original_folder"].map(lambda f: any(s in f + "/" for s in SKIP))].reset_index(drop=True)
    folders = (df["contributor"] + ":" + df["original_folder"]).to_numpy(dtype=object)

    name_ext = (df["file_name"].map(clean_name) + " " + df["extension"]).str.strip()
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


if __name__ == "__main__":
    main()
