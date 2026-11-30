"""Reproduce the nine frozen model comparisons after retrain.py. See --help."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
MODELS = ["Global median", "Neighbourhood median", "Core OLS", "Ridge", "Decision Tree",
          "Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost"]
SPLITS = ["train", "validation", "test"]
KEYS = ["Deed No.", "Sale Date", "Town Code", "Property Class", "Sale Price"]


def prepare(run, cache):
    from finish_project import original, sales, frame_from_bundle, bin_matrix
    b = original()
    for split in SPLITS:
        d = sales([split])
        matrix = np.lib.format.open_memmap(cache / f"{split}.npy", mode="w+", dtype="uint8",
                                           shape=(len(d), len(b["edges"])))
        for start in range(0, len(d), 5000):
            rows = d.iloc[start:start + 5000]
            encoded = b["encoder"].transform(frame_from_bundle(b, rows)).astype("float32")
            matrix[start:start + len(rows)] = bin_matrix(encoded, b["edges"])
        d[KEYS].to_csv(cache / f"{split}-keys.csv.gz", index=False)
        del matrix


def fit(run, cache, name):
    from benchmark_trees import design, estimators
    from benchmark_baselines import NEIGHBOURHOOD
    from prepare_sales import CATEGORIES, FEATURES, model_frame
    if name in MODELS[:4]:
        columns = FEATURES + ["Sale Price", "Sale Date", "split", "Deed No."]
        d = pd.read_csv(run / "stage2/sales.csv.gz", usecols=columns,
                        dtype=dict.fromkeys(CATEGORIES + ["Deed No."], str))
        parts = [d[(d.split == split) & (d["Sale Price"] > 1)] for split in SPLITS]
        del d
        tr = parts[0]
        y = tr["Sale Price"].to_numpy()
        if name == "Global median":
            predictions = [np.full(len(p), np.median(y)) for p in parts[1:]]
        elif name == "Neighbourhood median":
            local = tr.groupby(NEIGHBOURHOOD)["Sale Price"].median()
            predictions = [local.reindex(pd.MultiIndex.from_frame(p[NEIGHBOURHOOD])).fillna(np.median(y)).to_numpy()
                           for p in parts[1:]]
        else:
            frames = [model_frame(tr, p, False) for p in parts]
            core = name == "Core OLS"
            numeric = (["Building Square Feet", "Building Square Feet missing", "Land Square Feet", "Age"]
                       if core else list(frames[0].columns.difference(CATEGORIES)))
            categories = ["Property Class", "Town Code"] if core else CATEGORIES
            _, matrices = design(frames, numeric, categories, drop="first" if core else None)
            model = LinearRegression() if core else Ridge(alpha=10, solver="lsqr", tol=1e-6)
    else:
        y = pd.read_csv(cache / "train-keys.csv.gz", usecols=["Sale Price"])["Sale Price"].to_numpy()
        matrices = [np.load(cache / f"{split}.npy", mmap_mode="r") for split in SPLITS]
        curves = pd.read_csv(run / "stage4/learning_curves.csv")
        depths = curves.query("Features == 'Original' and Model == 'Decision Tree'")
        depth = int(depths.loc[depths.Validation_MAE.idxmin(), "depth_or_round"])
        model = next(m for n, k, m in estimators() if n == name and (n != "Decision Tree" or k == depth))
        if name == "Random Forest":
            model.set_params(n_jobs=2)
    if name not in MODELS[:2]:
        target = np.log(y)
        # Preserve the original reduction order for LSQR and XGBoost histograms.
        with threadpool_limits(limits=4 if name in ["Core OLS", "Ridge", "XGBoost"] else 2):
            model.fit(matrices[0], target)
        predictions = [np.exp(np.clip(model.predict(m), target.min(), target.max())) for m in matrices[1:]]
    for split, values in zip(SPLITS[1:], predictions):
        np.save(cache / f"{split}-{name}.npy", values)


def summarize(run, cache):
    from benchmark_baselines import score
    reference = pd.read_csv(run / "stage4/metrics.csv")
    reference = reference[reference.Features.isin(["Original", "Stage 3"])]
    lo, hi = pd.read_csv(cache / "train-keys.csv.gz", usecols=["Sale Price"])["Sale Price"].quantile([.1,.9])
    records, checks, parts = [], [], []
    for split, year in zip(SPLITS[1:], [2018, 2019]):
        d = pd.read_csv(cache / f"{split}-keys.csv.gz", dtype=dict.fromkeys(KEYS[:4], str)).rename(columns={"Sale Price":"Actual"})
        assert d["Deed No."].is_unique and d["Sale Date"].str.startswith(str(year)).all()
        d["Year"] = year
        d["Price segment"] = np.select([d.Actual <= lo, d.Actual >= hi], ["Low", "High"], "Middle")
        for name in MODELS:
            d[name] = np.load(cache / f"{split}-{name}.npy")
            assert np.isfinite(d[name]).all() and d[name].gt(0).all()
            groups = [("Year", str(year), d)]
            for field in ["Town Code", "Property Class", "Price segment"]:
                groups.extend((field, k, g) for k, g in d.groupby(field, dropna=False))
            groups.append(("Million-dollar sales", "At least $1m", d[d.Actual >= 1e6]))
            for field, key, group in groups:
                metrics = score(group.Actual, group[name])
                records.append(dict(Year=year, Model=name, Field=field, Group=key, **metrics))
                segment = "All" if field == "Year" else key if field == "Price segment" else None
                if segment in ["All", "High", "Low"]:
                    row = reference[(reference.Model == name) & (reference.Split == split.title()) &
                                    (reference.Segment == segment)].iloc[0]
                    gap = metrics["MAE_USD"] - row.MAE_USD
                    checks.append(dict(Year=year, Model=name, Segment=segment, Sales=len(group),
                                       Replay_MAE=metrics["MAE_USD"], Archived_MAE=row.MAE_USD, Difference_USD=gap))
                    assert len(group) == row.Sales and abs(gap) < .02, (name, year, segment, gap)
        archive = run / ("final/calibration_sales.csv.gz" if split == "validation" else
                         "stage4/winner_test_predictions.csv.gz")
        saved = pd.read_csv(archive, dtype={"Deed No.": str})
        assert np.array_equal(saved["Deed No."], d["Deed No."])
        assert np.array_equal(saved["Sale Price" if split == "validation" else "Actual"], d.Actual)
        np.testing.assert_allclose(saved.Predicted, d["XGBoost"], rtol=1e-6)
        parts.append(d)
    matched = pd.concat(parts, ignore_index=True)
    assert matched["Deed No."].is_unique
    dest = PACKAGE / "data"
    matched.to_csv(dest / "crossmodel_predictions.csv.gz", index=False)
    pd.DataFrame(records).to_csv(dest / "crossmodel_groups.csv", index=False)
    pd.DataFrame(checks).to_csv(dest / "crossmodel_verification.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed training directory containing stage2 and stage4")
    parser.add_argument("job", choices=["prepare", "fit", "summarize", "all"])
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    run = args.run.resolve()
    sys.path.insert(0, str(run))
    cache = run / ".crossmodel-cache"
    cache.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        if args.job in ["prepare", "all"]:
            prepare(run, cache)
        if args.job in ["fit", "all"]:
            if args.job == "fit" and not args.model:
                parser.error("fit requires --model")
            for name in ([args.model] if args.job == "fit" else MODELS):
                fit(run, cache, name)
                print(name, flush=True)
        if args.job in ["summarize", "all"]:
            summarize(run, cache)
