"""Reproduce Stage 3 with python benchmark_baselines.py after Stage 2."""
import argparse
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_sales import ROOT, FEATURES, CATEGORIES, model_frame

OUT = ROOT / "stage3"
NEIGHBOURHOOD = ["Town Code", "Neighborhood Code"]


def plot_training_features(train):
    columns = ["Building Square Feet", "Land Square Feet", "Rooms", "Bedrooms", "Age", "Sale Price"]
    values = train[columns]
    corr = values.corr()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    points = values.dropna(subset=["Building Square Feet"]).sample(n=min(5000, values["Building Square Feet"].count()), random_state=42)
    axes[0].scatter(points["Building Square Feet"], points["Sale Price"], s=5, alpha=.2)
    axes[0].set(xscale="log", yscale="log", xlabel="Building area (sq ft)", ylabel="Sale price (USD)",
                title="Observed sales with recorded building area")
    ax = axes[1]
    img = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = ["Building area", "Land area", "Rooms", "Bedrooms", "Age", "Sale price"]
    ax.set(xticks=range(6), yticks=range(6), yticklabels=labels, title="Training correlations (available pairs)")
    ax.set_xticklabels(labels, rotation=45, ha="right")
    fig.colorbar(img, ax=ax)
    fig.savefig(OUT / "training_features.png", dpi=140)
    plt.close(fig)
    return corr.at["Rooms", "Bedrooms"]


def score(actual, prediction):
    return {
        "Sales": len(actual),
        "MAE_USD": mean_absolute_error(actual, prediction),
        "RMSE_USD": root_mean_squared_error(actual, prediction),
        "R2": r2_score(actual, prediction),
        "Median_APE_pct": np.median(np.abs(prediction - actual) / actual) * 100,
        "Log_RMSE": root_mean_squared_error(np.log(actual), np.log(prediction)),
        "Mean_signed_error_USD": np.mean(prediction - actual),
    }


def main(include_dollar_sales=False):
    required = FEATURES + ["Sale Date", "Sale Price", "split"]
    chunks = pd.read_csv(ROOT / "stage2/sales.csv.gz", usecols=required,
                         dtype=dict.fromkeys(CATEGORIES, str), chunksize=50000)
    data = pd.concat([c[c.split.isin(["train", "validation"])] for c in chunks], ignore_index=True)
    one_dollar = data.loc[data["Sale Price"] == 1, "split"].value_counts()
    if not include_dollar_sales:
        data = data[data["Sale Price"] > 1]
    train = data[data.split == "train"]
    val = data[data.split == "validation"]
    assert train["Sale Date"].max() < val["Sale Date"].min()
    y = train["Sale Price"].to_numpy()
    actual = val["Sale Price"].to_numpy()
    median = np.median(y)
    local = train.groupby(NEIGHBOURHOOD)["Sale Price"].median()
    matched = local.reindex(pd.MultiIndex.from_frame(val[NEIGHBOURHOOD]))
    predictions = {("Global median", "Median"): np.full(len(val), median),
                   ("Neighbourhood median", "Median"): matched.fillna(median).to_numpy()}
    x = model_frame(train, train, False)
    v = model_frame(train, val, False)
    bounds = (y.min(), y.max())
    clipped = {}
    for name in ["Core OLS", "Ridge"]:
        if name == "Core OLS":
            numeric = ["Building Square Feet", "Building Square Feet missing", "Land Square Feet", "Age"]
            categorical = ["Property Class", "Town Code"]
        else:
            numeric = list(x.columns.difference(CATEGORIES))
            categorical = CATEGORIES
        encoder = ColumnTransformer([
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", drop="first" if name == "Core OLS" else None), categorical),
        ])
        design = encoder.fit_transform(x)
        future = encoder.transform(v)
        for target in ["Raw price", "Log price"]:
            model = LinearRegression() if name == "Core OLS" else Ridge(alpha=10, solver="lsqr", tol=1e-6)
            model.fit(design, y if target == "Raw price" else np.log(y))
            pred = model.predict(future)
            lower, upper = bounds if target == "Raw price" else np.log(bounds)
            clipped[name, target] = int(((pred < lower) | (pred > upper)).sum())
            pred = np.clip(pred, lower, upper)
            predictions[name, target] = np.exp(pred) if target == "Log price" else pred

    low, high = np.quantile(y, [.1, .9])
    segments = {"All": np.ones(len(val), dtype=bool), "Low": actual <= low,
                "Middle": (actual > low) & (actual < high), "High": actual >= high}
    records = []
    for (name, target), pred in predictions.items():
        assert np.isfinite(pred).all() and (pred > 0).all()
        for segment, mask in segments.items():
            records.append(dict(Model=name, Target=target, Segment=segment, **score(actual[mask], pred[mask])))
    scores = pd.DataFrame(records)
    overall = scores[scores.Segment == "All"].sort_values("MAE_USD")
    choice = overall[overall.Model == "Ridge"].iloc[0].Target
    OUT.mkdir(exist_ok=True)
    room_correlation = plot_training_features(train)
    scores.to_csv(OUT / "validation_metrics.csv", index=False)
    lines = [
        "# Stage 3 · Sale-price baselines", "",
        f"The initial positive-price cohort included {one_dollar['train']:,} training and "
        f"{one_dollar['validation']:,} validation sales recorded at exactly one dollar. "
        + ("This sensitivity run includes them." if include_dollar_sales else
           "For this market-value benchmark we exclude those nominal amounts and retain other positive prices. "
           "This price rule alone cannot establish that every remaining transaction was at market value. "
           "Use the same evaluation cohort for Stage 4."), "",
        f"Fit on {len(y):,} sales from 2013–2017 and evaluate on all {len(actual):,} sales in 2018. "
        "2019 remains the final test period. All preprocessing statistics and price bounds come from training.",
        "", "The historical neighbourhood median groups by township and neighbourhood code. "
        f"{matched.isna().sum():,} validation sales required the global fallback of ${median:,.0f}. "
        "Medians are calculated once at the training cutoff. Both estimators predict dollars directly.",
        "", "Core OLS uses building area, its missing indicator, land area, age, property class and township. "
        "Ridge uses the Stage 2 candidate predictors, global numeric medians, missing indicators, "
        "standardization and one-hot encoding with a fixed penalty of 10. These are reference models. "
        "Sale-year assessor characteristics retain the within-year timing uncertainty documented in Stage 2.",
        "", f"Rooms and bedrooms have a training Pearson correlation of {room_correlation:.2f}. "
        "This overlap motivates a regularized full-feature linear model. See training_features.png for the training relationships.",
        "", "## Validation performance", "",
        "| Model | Fit target | MAE (USD) | RMSE (USD) | R² | Median absolute % error |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in overall.itertuples():
        lines.append(f"| {r.Model} | {r.Target} | {r.MAE_USD:,.0f} | {r.RMSE_USD:,.0f} | {r.R2:.3f} | {r.Median_APE_pct:.1f}% |")
    lines += ["", f"Use **{choice.lower()}** for the Stage 4 learned-model benchmark, selected by Ridge validation MAE. "
              "Log fits are exponentiated directly. As a shared prediction rule, linear estimates are bounded "
              f"to the training price range (${bounds[0]:,.0f}–${bounds[1]:,.0f}). Actual prices remain unchanged.",
              "", "Validation estimates affected by the bounds: " + ", ".join(f"{m} ({t}): {n:,}" for (m,t),n in clipped.items()) + ".",
              "", f"## Errors by price segment", "",
              f"Low and high use the training 10th and 90th percentiles (${low:,.0f} and ${high:,.0f}). "
              "Positive signed error means overvaluation. Metrics for all segments and fits are in validation_metrics.csv.", "",
              "| Model | Target | Low MAE (USD) | High MAE (USD) | Low mean signed error | High mean signed error |",
              "|---|---|---:|---:|---:|---:|"]
    for (name, target), group in scores.groupby(["Model","Target"], sort=False):
        by = group.set_index("Segment")
        lines.append(f"| {name} | {target} | {by.at['Low','MAE_USD']:,.0f} | {by.at['High','MAE_USD']:,.0f} | {by.at['Low','Mean_signed_error_USD']:+,.0f} | {by.at['High','Mean_signed_error_USD']:+,.0f} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-dollar-sales", action="store_true")
    args = parser.parse_args()
    if args.include_dollar_sales:
        OUT = OUT / "all_positive"
        OUT.parent.mkdir(exist_ok=True)
    main(args.include_dollar_sales)
