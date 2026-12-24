import os
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config.customdata import clean_name
from scripts.content_extractor import extract_content, needs_content

BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# дообученная модель Балжан лежит на Hugging Face и скачивается сама, как и исходная
# (если есть локальная копия в models/minilm-file2folder, берём её)
FINETUNED_HF = "balzhanbd/minilm-file2folder"
_local = Path(__file__).resolve().parent.parent / "models" / "minilm-file2folder"
FINETUNED = str(_local) if _local.is_dir() else FINETUNED_HF

# по умолчанию ансамбль: исходная + дообученная
# можно указать свои модели через запятую: MODEL_NAME=модель1,модель2
MODEL_NAME = os.getenv("MODEL_NAME") or f"{BASE_MODEL},{FINETUNED}"
MODEL_NAMES = [m.strip() for m in MODEL_NAME.split(",") if m.strip()]


@lru_cache(maxsize=None)
def load_model(name):
    return AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()


def embed_one(name, texts):
    tokenizer, model = load_model(name)
    if "e5" in name:  # модели e5 ждут такую приставку
        texts = ["query: " + t for t in texts]
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        output = model(**tokens).last_hidden_state
    mask = tokens["attention_mask"].unsqueeze(-1)
    return F.normalize((output * mask).sum(dim=1) / mask.sum(dim=1), dim=1)


def embed(texts):
    # склеиваем векторы всех моделей и делим на корень из их числа:
    # тогда косинус двух таких векторов = среднее косинусов по моделям
    vectors = [embed_one(name, texts) for name in MODEL_NAMES]
    return torch.cat(vectors, dim=1) / len(vectors) ** 0.5


def file_to_text(path):
    path = Path(path)
    # OCR медленный, поэтому запоминаем текст, пока файл не изменился
    return _file_to_text(str(path), path.stat().st_mtime)


@lru_cache(maxsize=2000)
def _file_to_text(path, mtime):
    path = Path(path)
    name = clean_name(path.name)
    text = f"{name} {path.suffix.lower().lstrip('.')}"
    if needs_content(path.name):  # по имени непонятно, читаем файл
        text += " " + extract_content(path).text[:500]
    return text.strip()


def folder_vectors(root, folders, max_files=50):
    # папку описываем её названием и именами файлов внутри,
    # так модель видит, что в "Source_Serif_4" шрифты, а в "loopi" код
    vectors = []
    for folder in folders:
        names = []
        for dirpath, dirnames, filenames in os.walk(Path(root) / folder) if max_files else []:
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            names += [f"{clean_name(f)} {Path(f).suffix.lstrip('.')}".strip()
                      for f in filenames if not f.startswith(".")]
            if len(names) >= max_files:
                break
        vector = embed([folder.lower()])[0]
        if names:
            vector = vector + embed(names[:max_files]).mean(dim=0)
        vectors.append(vector / vector.norm())
    return torch.stack(vectors)


def rank_folders(path, folders, vectors, k=3):
    scores = embed([file_to_text(path)])[0] @ vectors.T
    order = scores.argsort(descending=True)[:k]
    return [(folders[i], round(scores[i].item(), 3)) for i in order.tolist()]


def suggest_folders(path, folders, k=3):
    scores = (embed([file_to_text(path)]) @ embed([f.lower() for f in folders]).T)[0]
    order = scores.argsort(descending=True)[:k]
    return [(folders[i], round(scores[i].item(), 3)) for i in order.tolist()]


if __name__ == "__main__":
    # python -m app.predictor файл папка1 папка2 папка3
    for folder, score in suggest_folders(sys.argv[1], sys.argv[2:]):
        print(f"{score:.3f}  {folder}")
