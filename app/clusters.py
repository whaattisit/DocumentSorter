from collections import Counter
from pathlib import Path
import numpy as np

from sklearn.cluster import AgglomerativeClustering

from app.predictor import embed, file_to_text, folder_vectors
from app.sorter import FOLDER_FILES, MIN_MARGIN, MIN_SCORE, get_folders 
from itertools import combinations

from config.customdata import clean_name
from scripts.content_extractor import GENERIC_WORDS


MAX_DISTANCE = 0.7   # насколько похожими должны быть файлы в одной группе (как в cluster.ipynb)
MIN_NAME_SCORE = 0.5  # если ниже, название берём из имён файлов

# названия папок, как в cluster.ipynb, на трёх языках (модель сравнивает с английским)
NAMES = {
    "Physics": ("Физика", "Физика"),
    "Mathematics": ("Математика", "Математика"),
    "Lectures": ("Лекции", "Дәрістер"),
    "Laboratory works": ("Лабораторные работы", "Зертханалық жұмыстар"),
    "Homework": ("Домашние задания", "Үй тапсырмалары"),
    "Exams and quizzes": ("Экзамены", "Емтихандар"),
    "Practice": ("Практика", "Практика"),
    "Reports": ("Отчёты", "Есептер"),
    "Project management": ("Проекты", "Жобалар"),
    "Programming": ("Программирование", "Бағдарламалау"),
    "Machine Learning": ("Machine Learning", "Machine Learning"),
    "Flutter": ("Flutter", "Flutter"),
    "Resume": ("Резюме", "Түйіндеме"),
    "Diploma": ("Диплом", "Диплом"),
    "Finance": ("Финансы", "Қаржы"),
    "Documents": ("Документы", "Құжаттар"),
    "Spanish": ("Испанский", "Испан тілі"),
}
GROUP = {"ru": "Группа", "kk": "Топ", "en": "Group"}


def translate(name, lang):
    ru, kk = NAMES[name]
    return {"ru": ru, "kk": kk}.get(lang, name)


def name_from_files(files):
    # самое частое слово из имён файлов, например "flutter" или "kotlin"
    words = Counter()
    for f in files:
        words.update({w for w in clean_name(f).split() if len(w) >= 3 and w not in GENERIC_WORDS})
    common = [w for w, n in words.most_common() if n >= 2]
    return common[0].capitalize() if common else None

def cluster_with_folders(file_vecs, folder_vecs):
    # папки и файлы кластеризуются вместе, папки идут первыми
    n = len(folder_vecs)
    points = np.vstack([*folder_vecs, *file_vecs])
    if len(points) < 2:  # sklearn нужно минимум 2 объекта
        return [{"folder": None, "files": [0]}]

    dist = np.clip(1 - points @ points.T, 0, None)  # косинусное расстояние
    dist[:n, :n] = 1e9  # две существующие папки не должны попасть в одну группу
    np.fill_diagonal(dist, 0)
    labels = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                     distance_threshold=MAX_DISTANCE).fit_predict(dist)

    clusters = []
    for label in sorted(set(labels)):
        idx = np.flatnonzero(labels == label)
        files = [int(i) - n for i in idx if i >= n]
        folder = next((int(i) for i in idx if i < n), None)
        if files:
            clusters.append({"folder": folder, "files": files})
    return clusters


def suggest_new_folders(root, files, lang="ru"):
    root = Path(root)
    paths = [root / Path(f).name for f in files]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        return []

    emb = embed([file_to_text(p) for p in paths]).numpy()
    folders = get_folders(root)
    folder_emb = folder_vectors(root, folders, FOLDER_FILES).numpy() if folders else []
    names = list(NAMES)
    name_emb = embed([n.lower() for n in names]).numpy()

    groups = {}
    unnamed = 0   
    for c in cluster_with_folders(emb, folder_emb):
        group_files = [paths[i].name for i in c["files"]]
        if c["folder"] is not None:
            name = folders[c["folder"]]
        else:
            if len(c["files"]) < 2: 
                continue
            center = emb[c["files"]].mean(axis=0)
            scores = name_emb @ center / ((center @ center) ** 0.5)
            best = int(scores.argmax())
            if scores[best] >= MIN_NAME_SCORE:
                name = translate(names[best], lang)
            else:
                name = name_from_files(group_files)
                if not name:
                    word = GROUP.get(lang, "Group")
                    unnamed += 1
                    while (root / f"{word} {unnamed}").exists():
                        unnamed += 1
                    name = f"{word} {unnamed}"

        same = name if name in folders else next((f for f in folders if f.lower() == name.lower()), None)
        if same:
            name = same
        elif (root / name).exists():  # имя занято проектом или служебной папкой
            name = f"{name} (2)"

        group = groups.setdefault(name, {"name": name, "files": [], "exists": same is not None})
        group["files"] += group_files
    return sorted(groups.values(), key=lambda g: -len(g["files"]))