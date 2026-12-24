"""Baseline из методологии: TF-IDF по символьным n-граммам + Logistic Regression
против нашего энкодера (файл и папка одним энкодером, косинус).

Две проверки на реальных именах файлов (datasets/raw/filenames_*.csv):
  1) известные папки: файлы делим 80/20, папки те же, baseline учится на 80%
  2) новые папки: 20% папок откладываем целиком, baseline их не видел и угадать не может,
     а энкодеру переобучение не нужно, он просто сравнивает файл с названием папки
Ещё считаем точность, когда выбор из 10 папок (правильная + 9 случайных): у человека обычно столько,
а не 473 сразу.

Запуск:  python scripts/baseline.py
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.customdata import clean_name  # noqa: E402
from app.predictor import BASE_MODEL, FINETUNED, embed_one  # noqa: E402

SEED = 42
MIN_FILES = 5        # папки, где меньше файлов, не берём: их не разделить на train/test
MIN_SCORE, MIN_MARGIN = 0.35, 0.10        # пороги Needs review для одной модели (как в app/sorter.py)
MIN_SCORE_ENS, MIN_MARGIN_ENS = 0.30, 0.05  # для ансамбля


def copy_group(folder):
    # копии одной папки (lab2, lab2 2, Web-Dev-main-3) считаем одной папкой
    parts = folder.split("/")[1:]
    parts = [re.sub(r"(\s\(\d+\)|[\s\-]\d+)$", "", p) for p in parts]
    return "/".join(parts)


def folder_text(group):
    text = " ".join(group.split("/"))
    text = re.sub(r"([a-zа-яё])([A-ZА-ЯЁ])", r"\1 \2", text)
    text = re.sub(r"[\W\d_]+", " ", text)
    return text.lower().strip()


def load_data():
    frames = [pd.read_csv(p, keep_default_na=False) for p in sorted((ROOT / "datasets" / "raw").glob("filenames_*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["original_folder"].str.contains("/")]          # без Downloads, Desktop, Documents: там всё вперемешку
    df["group"] = df["original_folder"].apply(copy_group)
    df["name"] = df["file_name"].apply(clean_name)
    df["text"] = (df["name"] + " " + df["extension"].astype(str).str.lower()).str.strip()
    df = df[df["name"].str.len() >= 3]                        # пустые и мусорные имена
    df = df.drop_duplicates(["text", "group"])
    df["folder"] = df["group"].apply(folder_text)
    df = df[df["folder"] != ""]
    counts = df["group"].value_counts()
    return df[df["group"].isin(counts[counts >= MIN_FILES].index)].reset_index(drop=True)


def embed(models, texts, batch=128):
    # несколько моделей = ансамбль: косинус склеенных векторов = среднее косинусов
    parts = []
    for m in models:
        vecs = [embed_one(m, texts[i:i + batch]) for i in range(0, len(texts), batch)]
        parts.append(torch.cat(vecs))
    return (torch.cat(parts, dim=1) / len(parts) ** 0.5).numpy()


def metrics(true, scores, classes):
    # scores: файлы x папки, classes: названия папок по столбцам
    order = np.argsort(-scores, axis=1)
    pred = classes[order[:, 0]]
    top3 = (classes[order[:, :3]] == true[:, None]).any(axis=1)
    return {
        "accuracy": (pred == true).mean(),
        "macro F1": f1_score(true, pred, labels=np.unique(true), average="macro", zero_division=0),
        "top-3": top3.mean(),
    }, pred, order


K = 10  # реалистичный случай: у человека ~10 папок, правильная + 9 случайных


def make_candidates(true, classes, seed=SEED):
    # для каждого файла: индекс правильной папки + 9 случайных других
    rng = np.random.default_rng(seed)
    idx = {c: i for i, c in enumerate(classes)}
    cand = np.empty((len(true), K), dtype=int)
    for r, t in enumerate(true):
        others = rng.choice(np.delete(np.arange(len(classes)), idx[t]), K - 1, replace=False)
        cand[r] = np.append(others, idx[t])
    return cand


def at_k(scores, cand, true_idx):
    # точность, когда выбирать надо только из K папок
    s = np.take_along_axis(scores, cand, axis=1)
    order = np.argsort(-s, axis=1)
    picked = np.take_along_axis(cand, order, axis=1)
    return {f"acc @{K} папок": (picked[:, 0] == true_idx).mean(),
            f"top-3 @{K} папок": (picked[:, :3] == true_idx[:, None]).any(axis=1).mean()}


def review(scores, order, pred, true, ensemble):
    s_min, m_min = (MIN_SCORE_ENS, MIN_MARGIN_ENS) if ensemble else (MIN_SCORE, MIN_MARGIN)
    best = scores[np.arange(len(scores)), order[:, 0]]
    second = scores[np.arange(len(scores)), order[:, 1]]
    sure = (best >= s_min) & (best - second >= m_min)
    return {"в Needs review": 1 - sure.mean(),
            "верно из разложенных": (pred[sure] == true[sure]).mean() if sure.any() else np.nan}


def encoder_rows(df_train, df_test, candidates, models, label, with_files, cand):
    t = time.perf_counter()
    f = embed(models, df_test["text"].tolist())
    ms = (time.perf_counter() - t) / len(df_test) * 1000
    classes = np.array(candidates)
    g = embed(models, [folder_text(c) for c in candidates])
    if with_files:  # как в приложении: папка = название + среднее имён её файлов (только из train)
        train_vecs = embed(models, df_train["text"].tolist())
        for j, c in enumerate(candidates):
            mask = (df_train["group"] == c).to_numpy()
            if mask.any():
                v = g[j] + train_vecs[mask].mean(axis=0)
                g[j] = v / np.linalg.norm(v)
    scores = f @ g.T
    true = df_test["group"].to_numpy()
    row, pred, order = metrics(true, scores, classes)
    row.update(review(scores, order, pred, true, len(models) > 1))
    idx = {c: i for i, c in enumerate(candidates)}
    row.update(at_k(scores, cand, np.array([idx[t] for t in true])))
    row["мс на файл"] = ms
    return {"модель": label, **row}


def run_known(df, models):
    train, test = train_test_split(df, test_size=0.2, stratify=df["group"], random_state=SEED)
    print(f"\n=== 1) Известные папки: train {len(train)}, test {len(test)} файлов, {df['group'].nunique()} папок ===")
    rows = []

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, C=10)
    clf.fit(vec.fit_transform(train["text"]), train["group"])
    t = time.perf_counter()
    proba = clf.predict_proba(vec.transform(test["text"]))
    ms = (time.perf_counter() - t) / len(test) * 1000
    true = test["group"].to_numpy()
    row, _, _ = metrics(true, proba, clf.classes_)
    candidates = sorted(df["group"].unique())
    cand = make_candidates(true, candidates)
    full = np.full((len(test), len(candidates)), -np.inf)   # вероятности baseline по всем папкам
    pos = {c: i for i, c in enumerate(candidates)}
    full[:, [pos[c] for c in clf.classes_]] = proba
    row.update(at_k(full, cand, np.array([pos[t] for t in true])))
    rows.append({"модель": "baseline: TF-IDF char + LogReg", **row, "в Needs review": np.nan,
                 "верно из разложенных": np.nan, "мс на файл": ms})

    for name, ms_ in models.items():
        rows.append(encoder_rows(train, test, candidates, ms_, f"{name}, папка = название", False, cand))
        rows.append(encoder_rows(train, test, candidates, ms_, f"{name}, папка = название + файлы", True, cand))
    return pd.DataFrame(rows)


def run_new(df, models):
    groups = df["group"].unique()
    rng = np.random.default_rng(SEED)
    new = set(rng.choice(groups, size=int(len(groups) * 0.2), replace=False))
    train, test = df[~df["group"].isin(new)], df[df["group"].isin(new)]
    test = test[~test["text"].isin(train["text"])]
    print(f"\n=== 2) Новые папки: {len(new)} папок ({len(test)} файлов) baseline не видел при обучении ===")
    # правильной папки нет среди классов baseline, поэтому он всегда ошибается, в том числе из 10 папок
    rows = [{"модель": "baseline: TF-IDF char + LogReg", "accuracy": 0.0, "macro F1": 0.0, "top-3": 0.0,
             "в Needs review": np.nan, "верно из разложенных": np.nan,
             f"acc @{K} папок": 0.0, f"top-3 @{K} папок": 0.0, "мс на файл": np.nan}]
    candidates = sorted(groups)  # энкодер выбирает среди всех папок, как в приложении
    cand = make_candidates(test["group"].to_numpy(), candidates)
    for name, ms_ in models.items():
        # у новых папок файлов в train нет, так что для них это только название
        rows.append(encoder_rows(train, test, candidates, ms_, name, True, cand))
    return pd.DataFrame(rows)


def main():
    df = load_data()
    print(f"Файлов: {len(df)}, папок: {df['group'].nunique()} (только папки, где не меньше {MIN_FILES} файлов)")
    models = {"исходная MiniLM": [BASE_MODEL]}
    if FINETUNED.is_dir():
        models["дообученная"] = [str(FINETUNED)]
        models["ансамбль"] = [BASE_MODEL, str(FINETUNED)]
        print("Внимание: дообученная модель училась на этих же именах файлов (preprocessed.csv),"
              " её цифры здесь завышены. Честное сравнение: baseline против исходной MiniLM.")

    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format)
    for run in (run_known, run_new):
        print(run(df, models).to_string(index=False))


if __name__ == "__main__":
    main()
