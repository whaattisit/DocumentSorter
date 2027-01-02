# This file is required for calculating the ARI and V-measure metrics. 
# The files used for these measurements can be downloaded from the archive linked in the README.
# The threshold is determined using the `split=tune` set, and the final ARI is calculated on the `split=test` set.
# Log is evaluation_log.txt in the ROOT.


# Metrics evaluation
# Create folder "files" in evaluation folder
# Also create label.csv file, with labels for each file in "files"
# Launch this script from ROOT

import csv, json, os, subprocess, sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TUNED = "balzhanbd/minilm-file2folder"
MODELS = {"base": BASE, "fine-tuned": TUNED, "ensemble": f"{BASE},{TUNED}"}
MODES = {"names": "ask for content only for ambiguous names", "read_all": "ask for content for all files"}
THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8)


def run(mode):
    sys.path.insert(0, str(ROOT))
    from sklearn.metrics import adjusted_rand_score, v_measure_score
    import app.predictor as pr
    import app.clusters as cl
    from scripts.content_extractor import extract_content

    original = pr.needs_content
    needs = (lambda name: True) if mode == "read_all" else original
    pr.needs_content = needs

    with open(HERE / "labels.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    true = {r["file"]: r["label"] for r in rows}
    split = {s: [r["file"] for r in rows if r.get("split", "test") == s] for s in ("tune", "test")}

    def score(files, d):
        cl.MAX_DISTANCE = d
        groups = cl.suggest_new_folders(HERE / "files", files, "en")
        pred = {n: g["name"] for g in groups for n in g["files"]}
        labels = [pred.get(n, f"__alone__{n}") for n in files]
        y = [true[n] for n in files]
        return adjusted_rand_score(y, labels), v_measure_score(y, labels), pred

    # Getting threshold from app, if there's no tune-files
    best = cl.MAX_DISTANCE
    tune_ari = None
    if split["tune"]:
        print("Tuning threshold:")
        results = {d: score(split["tune"], d)[0] for d in THRESHOLDS}
        for d, a in results.items():
            print(f"  Threshold {d}: ARI={a:.3f}")
        best = max(results, key=results.get)
        tune_ari = results[best]

    files = split["test"]
    ari, v, pred = score(files, best)
    read = [n for n in files if needs(n)]
    print(f"\nTEST: threshold={best} ARI={ari:.3f} V={v:.3f} files={len(files)} "
          f"Read={len(read)} Without group={len(files) - len(pred)}\n")
    print("File | Class | Group | Content | Received by model")
    for n in sorted(files, key=lambda n: (pred.get(n, "~"), true[n])):
        if needs(n):
            status = f"read ({extract_content(HERE / 'files' / n).status})"
        else:
            status = "DID NOT read"
        text = pr.file_to_text(HERE / "files" / n).replace("\n", " ")[:90]
        print(f"{n} | {true[n]} | {pred.get(n, '-')} | {status} | {text}")
    print("RESULT " + json.dumps({"tune": tune_ari, "test": ari, "d": best, "n": len(files)}))


def main():
    log = [f"Evaluation {datetime.now():%Y-%m-%d %H:%M}"]
    summary = []
    for mode, title in MODES.items():
        for model, model_id in MODELS.items():
            print(f"Calculating: {model}, {title}...", flush=True)
            env = {**os.environ, "MODEL_NAME": model_id, "READ_ALL": "0", "PYTHONIOENCODING": "utf-8"}
            out = subprocess.run([sys.executable, __file__, mode], env=env, check=True,
                                 stdout=subprocess.PIPE, encoding="utf-8").stdout
            body, result = out.rsplit("RESULT ", 1)
            log.append(f"\n{'=' * 70}\nModel: {model} | {title}\n{body}")
            summary.append((model, mode, json.loads(result)))

    table = ["Model | mode | threshold | ARI tune | ARI test"]
    for model, mode, r in summary:
        tune = "-" if r["tune"] is None else f"{r['tune']:.3f}"
        table.append(f"{model} | {mode} | {r['d']} | {tune} | {r['test']:.3f}")
    if all(r["tune"] is not None for _, _, r in summary):
        model, mode, r = max(summary, key=lambda s: s[2]["tune"])
        table.append(f"\nChoosen by tune: {model}, {mode}, threshold {r['d']}. "
                     f"ARI on test ({r['n']} files): {r['test']:.3f}")
    text = "\n".join(table)
    (ROOT / "evaluation_log.txt").write_text(text + "\n" + "\n".join(log), encoding="utf-8")
    print(f"\n{text}\n\nLog: {ROOT / 'evaluation_log.txt'}")


if __name__ == "__main__":
    run(sys.argv[1]) if len(sys.argv) > 1 else main()
