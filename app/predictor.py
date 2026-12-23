import os
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config.customdata import clean_name
from scripts.content_extractor import extract_content, needs_content

# когда модель дообучат, поменяем только этот путь
MODEL_NAME = os.getenv("MODEL_NAME", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@lru_cache(maxsize=1)
def load_model():
    return AutoTokenizer.from_pretrained(MODEL_NAME), AutoModel.from_pretrained(MODEL_NAME).eval()


def embed(texts):
    tokenizer, model = load_model()
    if "e5" in MODEL_NAME:  # модели e5 ждут такую приставку
        texts = ["query: " + t for t in texts]
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        output = model(**tokens).last_hidden_state
    mask = tokens["attention_mask"].unsqueeze(-1)
    return F.normalize((output * mask).sum(dim=1) / mask.sum(dim=1), dim=1)


def file_to_text(path):
    path = Path(path)
    name = clean_name(path.name)
    text = f"{name} {path.suffix.lower().lstrip('.')}"
    if needs_content(path.name):  # по имени непонятно, читаем файл
        text += " " + extract_content(path).text[:500]
    return text.strip()


def suggest_folders(path, folders, k=3):
    scores = (embed([file_to_text(path)]) @ embed([f.lower() for f in folders]).T)[0]
    order = scores.argsort(descending=True)[:k]
    return [(folders[i], round(scores[i].item(), 3)) for i in order.tolist()]


if __name__ == "__main__":
    # python -m app.predictor файл папка1 папка2 папка3
    for folder, score in suggest_folders(sys.argv[1], sys.argv[2:]):
        print(f"{score:.3f}  {folder}")
