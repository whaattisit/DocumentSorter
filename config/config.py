from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "datasets" / "raw"
DATA_CLEAN = ROOT / "datasets" / "preprocessed" / "cleandata.csv"
MODELS_DIR = ROOT / "models"

RANDOM_STATE = 42
