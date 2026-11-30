"""Inference with the final Cook County model, or an explicitly supplied benchmark."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "model"


def load_bundle(path=None):
    if sys.platform == "win32":
        import importlib.util
        if importlib.util.find_spec("xgboost") is None:
            # The DLL must be a real file. Keep unpacked files outside the submission.
            import tempfile
            from zipfile import ZipFile
            import atexit
            runtime = tempfile.TemporaryDirectory(prefix="cook-county-model-", ignore_cleanup_errors=True)
            with ZipFile(OUT / "windows-runtime.zip") as archive:
                archive.extractall(runtime.name)
            atexit.register(runtime.cleanup)
            sys.path.insert(0, runtime.name)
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
