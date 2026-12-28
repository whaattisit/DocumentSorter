from collections import Counter
from pathlib import Path

from sklearn.cluster import AgglomerativeClustering

from app.predictor import embed, file_to_text
from config.customdata import clean_name
from scripts.content_extractor import GENERIC_WORDS

MAX_DISTANCE = 0.5   # насколько похожими должны быть файлы в одной группе (как в cluster.ipynb)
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


def suggest_new_folders(root, files, lang="ru"):
    root = Path(root)
    paths = [root / Path(f).name for f in files]
    paths = [p for p in paths if p.is_file()]
    if len(paths) < 2:
        return []

    emb = embed([file_to_text(p) for p in paths])
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=MAX_DISTANCE).fit_predict(emb.numpy())

    names = list(NAMES)
    name_emb = embed([n.lower() for n in names])
    existing = {p.name.lower() for p in root.iterdir() if p.is_dir()}
    groups = []
    for label in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == label]
        if len(idx) < 2:  # один файл это не группа
            continue
        center = emb[idx].mean(dim=0)
        scores = name_emb @ (center / center.norm())
        best = int(scores.argmax())
        group_files = [paths[i].name for i in idx]
        if scores[best] >= MIN_NAME_SCORE:
            name = translate(names[best], lang)
        else:
            name = name_from_files(group_files) or f"{GROUP.get(lang, 'Group')} {len(groups) + 1}"
        groups.append({"name": name, "files": group_files, "exists": name.lower() in existing})
    return sorted(groups, key=lambda g: -len(g["files"]))
