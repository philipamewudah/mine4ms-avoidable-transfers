"""Directories and file names. Directories are created lazily (never at import time)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MINE4MS_DATA_DIR", BASE_DIR / "data"))
RAW_DATA_DIR = DATA_DIR / "raw"
RESULTS_DIR = Path(os.environ.get("MINE4MS_RESULTS_DIR", BASE_DIR / "results"))
CACHE_DIR = RESULTS_DIR / "cache"
RUNS_DIR = RESULTS_DIR / "runs"
EMBEDDING_CACHE_DIR = CACHE_DIR / "embeddings"
CONFIG_PATH = BASE_DIR / "config" / "framework_v3.yaml"

SURVEY_FILENAME = "MOQI_Qualtrics_Survey.csv"
RANDOM_SEED = 42


def ensure_dirs() -> None:
    for d in (RESULTS_DIR, CACHE_DIR, RUNS_DIR, EMBEDDING_CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
