"""Paths and shared loaders. Set AGING_WORKDIR to the reproduction working directory."""
import os
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
if "AGING_WORKDIR" not in os.environ:
    raise SystemExit("Set AGING_WORKDIR to the reproduction working directory (see README).")
WORK = Path(os.environ["AGING_WORKDIR"]).resolve()
RAW = WORK / "data/raw"
ARTIFACTS = WORK / "artifacts"
RESOURCES = WORK / "resources"
RESULTS = WORK / "results"
REFERENCE = Path(os.environ.get("AGING_REFERENCE", WORK / "reference"))
ORGANS = ["BAT", "Duodenum", "Heart", "Jejunum", "Kidney", "Liver", "Lung", "Muscle", "Stomach", "gWAT"]


def config():
    cfg = json.loads((CODE / "config/config.json").read_text(encoding="utf8"))
    cfg["_input_dir"] = str(RAW / "pansci")
    return cfg


def folds():
    return pd.read_csv(ARTIFACTS / "cv/folds_mouse_level.csv", dtype={"mouse_id": str})


def master():
    return pd.read_csv(ARTIFACTS / "tables/mouse_organ_master.csv", dtype={"mouse_id": str})


def ages():
    return master().drop_duplicates("mouse_id").set_index("mouse_id").age_months


def organ_data(organ):
    from clock.data import load_organ
    return load_organ(organ, sorted(set(folds().mouse_id)))


def split_positions(data, frame, repeat, fold):
    split = frame[(frame["repeat"] == repeat) & (frame.outer_fold == fold)]
    train = split[split.role == "train"]
    test = split[split.role == "test"]
    return (np.array([data.mouse_position[m] for m in train.mouse_id]),
            np.array([data.mouse_position[m] for m in test.mouse_id]),
            train.inner_fold.to_numpy())
