"""Inference with the final Cook County model, or an explicitly supplied benchmark."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "final"


def load_bundle(path=None):
    deps = ROOT / ".stage4-deps"
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    return joblib.load(path if path is not None else OUT / "winner.joblib")


def predict(bundle, properties):
    numeric = properties[bundle["numeric"]].apply(pd.to_numeric, errors="raise")
    categories = properties[bundle["categories"]].astype("string").fillna("Missing")
    frame = pd.concat([numeric.fillna(bundle["medians"]), numeric.isna().astype(float).add_suffix(" missing"),
                       categories], axis=1)
    matrix = bundle["encoder"].transform(frame).astype("float32")
    if bundle["pca"] is not None:
        pca = bundle["pca"]
        matrix = (matrix - pca.mean_) @ pca.components_[:bundle["components"]].T
    bins = np.column_stack([np.searchsorted(edge, matrix[:, j], side="left")
                            for j, edge in enumerate(bundle["edges"])]).astype(np.uint8)
    return np.exp(np.clip(bundle["model"].predict(bins), *bundle["log_bounds"]))
