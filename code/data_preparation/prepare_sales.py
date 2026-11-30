"""Run python prepare_sales.py from any directory. Requires pandas, matplotlib and scikit-learn."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from audit_dataset import CANDIDATES, ROOT

OUT = ROOT / "stage2"
KEYS = ["PIN", "Deed No.", "Sale Date", "Sale Price"]
GROUP = ["Property Class", "Town Code"]
NUMERIC = [
    "Land Square Feet", "Building Square Feet", "Rooms", "Bedrooms", "Half Baths",
    "Full Baths", "Fireplaces", "Age", "Number of Units", "Number of Commercial Units",
    "Longitude", "Latitude", "Percent Ownership", "Sale Year", "Sale Month",
]
FEATURES = [f for f in CANDIDATES if f not in {"Large Lot", "Renovation"}] + ["Sale Year", "Sale Month"]
CATEGORIES = [f for f in FEATURES if f not in NUMERIC]


def prepare():
    data = pd.read_csv(ROOT / "export.csv", dtype=str)
    counts = {"Raw records": len(data)}
    data = data.drop_duplicates().copy()
    counts["After removing exact duplicates"] = len(data)
    data["Sale Date"] = pd.to_datetime(data["Sale Date"], format="%m/%d/%Y", errors="coerce")
    data["Sale Price"] = pd.to_numeric(data["Sale Price"].str.replace(r"[$,]", "", regex=True), errors="coerce")
    # Count all deed occurrences before dropping invalid prices. A partial bundle is still a bundle.
    eligible = data["Multi Property Indicator"].eq("0") & ~data["Deed No."].duplicated(keep=False)
    data = data.loc[eligible].dropna(subset=KEYS).copy()
    data = data.loc[data["Sale Price"].gt(0)].copy()
    counts["Single-property, unique deed, positive price and complete keys"] = len(data)
    data = data.loc[~data.duplicated(["PIN", "Sale Date"], keep=False)].copy()
    counts["After excluding ambiguous same-parcel same-day transactions"] = len(data)
    data["Sale Year"] = data["Sale Date"].dt.year
    data["Sale Month"] = data["Sale Date"].dt.month
    for col in NUMERIC[:-2]:
        data[col] = pd.to_numeric(data[col].str.replace(r"[,%]", "", regex=True), errors="coerce")
    for col in set(NUMERIC) - {"Longitude", "Latitude"}:
        data.loc[data[col] < 0, col] = np.nan
    for col in ["Building Square Feet", "Land Square Feet"]:
        data.loc[data[col] == 0, col] = np.nan
    data.loc[data["Percent Ownership"] > 100, "Percent Ownership"] = np.nan
    # Broad bounding box for Cook County; retain the sale even if its coordinates fail.
    coords = data["Latitude"].between(41.4, 42.2) & data["Longitude"].between(-88.3, -87.4)
    data.loc[~coords, ["Latitude", "Longitude"]] = np.nan
    for col in CATEGORIES:
        data[col] = data[col].str.strip().replace({"": np.nan, "-5": np.nan})
    data["split"] = np.select([data["Sale Year"] <= 2017, data["Sale Year"] == 2018],
                              ["train", "validation"], default="test")
    return data[KEYS + ["split"] + FEATURES].sort_values(["Sale Date", "PIN"]), counts


def impute_numeric(train, other, grouped):
    """Fit medians on train only. Match class and township when at least 30 values exist."""
    values = other[NUMERIC].copy()
    if grouped:
        groups = train.groupby(GROUP)[NUMERIC]
        medians = groups.median().where(groups.count() >= 30)
        matched = medians.reindex(pd.MultiIndex.from_frame(other[GROUP]))
        matched.index = other.index
        values = values.fillna(matched)
    return values.fillna(train[NUMERIC].median())


def model_frame(train, other, grouped):
    numeric = impute_numeric(train, other, grouped)
    missing = other[NUMERIC].isna().astype(float).add_suffix(" missing")
    return pd.concat([numeric, missing, other[CATEGORIES].fillna("Missing")], axis=1)


def compare(train, validation):
    scores = []
    for label, grouped in [("Global median", False), ("Class and township median", True)]:
        x = model_frame(train, train, grouped)
        v = model_frame(train, validation, grouped)
        encoder = ColumnTransformer([
            ("numeric", StandardScaler(), x.columns.difference(CATEGORIES).tolist()),
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        ])
        model = make_pipeline(encoder, Ridge(alpha=10, solver="lsqr"))
        model.fit(x, np.log(train["Sale Price"]))
        predictions = np.exp(model.predict(v))
        scores.append((label, mean_absolute_error(validation["Sale Price"], predictions),
                       root_mean_squared_error(validation["Sale Price"], predictions)))
    return pd.DataFrame(scores, columns=["Strategy", "MAE_USD", "RMSE_USD"])


def main():
    OUT.mkdir(exist_ok=True)
    data, counts = prepare()
    train = data.loc[data.split == "train"]
    valid = data.loc[data.split == "validation"]
    test = data.loc[data.split == "test"]
    assert train["Sale Date"].max() < valid["Sale Date"].min() <= valid["Sale Date"].max() < test["Sale Date"].min()
    assert data["Deed No."].is_unique and not data.duplicated(["PIN", "Sale Date"]).any()
    data.to_csv(OUT / "sales.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    missing = train[FEATURES].isna()
    missing.mean().rename("training_missing_fraction").to_csv(OUT / "missingness.csv")
    profiles = []
    for field in ["Sale Year", "Town Code", "Property Class"]:
        profile = missing.groupby(train[field]).mean()
        profile.index.name = "value"
        profiles.append(profile.reset_index().assign(group=field))
    pd.concat(profiles).to_csv(OUT / "missingness_by_group.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    prices = train["Sale Price"]
    cap = prices.quantile(.99)
    axes[0, 0].hist(prices[prices <= cap], bins=50)
    axes[0, 0].set(xlabel="Sale price (USD)", title="Training sales through the 99th percentile")
    axes[0, 1].hist(np.log10(prices), bins=50)
    axes[0, 1].set(xlabel="log10 sale price (USD)", title="All training sales")
    missing.mean().nlargest(6).sort_values().plot.barh(ax=axes[1, 0])
    axes[1, 0].set(xlabel="Fraction missing", title="Highest training missingness")
    train.groupby("Sale Year")["Sale Price"].median().plot(marker="o", ax=axes[1, 1])
    axes[1, 1].set(title="Median training sale price", ylabel="USD", xticks=sorted(train["Sale Year"].unique()))
    fig.savefig(OUT / "training_data.png", dpi=140)
    plt.close(fig)
    scores = compare(train, valid)
    scores.to_csv(OUT / "imputation.csv", index=False)
    best = scores.loc[scores.MAE_USD.idxmin(), "Strategy"]
    report = [
        "# Stage 2 · Cook County residential sale preparation", "",
        *[f"- {name} — {n:,}" for name, n in counts.items()], "",
        "| Split | Years | Sales | Parcels also in training |", "|---|---|---:|---:|",
    ]
    for name, part in [("Training", train), ("Validation", valid), ("Final test", test)]:
        overlap = len(set(part["PIN"]) & set(train["PIN"])) if name != "Training" else "—"
        report.append(f"| {name} | {part['Sale Year'].min()}–{part['Sale Year'].max()} | {len(part):,} | {overlap} |")
    report += [
        "", "Different-date repeat sales are valid for the known-neighbourhood use case. "
        "PIN and deed are grouping keys. Use only FEATURES from prepare_sales.py as predictors. "
        "The benchmark excludes prior prices and parcel IDs. The test period was reserved for Stage 4 evaluation.",
        "", f"The table contains {len(FEATURES)} candidate predictors, including valuation year and month. "
        "Large Lot is blank and Renovation is sparse and timing-sensitive. The sale-year assessor snapshot "
        "is a proxy for property condition on the valuation date. Exact within-year changes remain uncertain.",
        "", "Impossible negative quantities, zero areas, invalid coordinate pairs, ownership above 100% "
        "and categorical -5 codes become missing. Ownership is in percentage points. "
        "Positive sale prices, including luxury sales, are retained. The raw-price chart truncates its display only.",
        "", "## Imputation experiment", "",
        "A fixed Ridge regression predicts log price with training-fitted scaling, numeric missingness indicators "
        "and one-hot categories (explicit missing level, unseen categories ignored). Both runs use identical sales. "
        "Grouped medians require 30 observed training values per field and group, with a global training median fallback.",
        "", "| Strategy | 2018 MAE (USD) | 2018 RMSE (USD) |", "|---|---:|---:|",
        *[f"| {s} | {mae:,.2f} | {rmse:,.2f} |" for s, mae, rmse in scores.itertuples(index=False, name=None)],
        "", f"Selected by lowest validation MAE: **{best}**. Verify this choice for other model families in benchmarking.",
        "", "The compressed sales table preserves missing values so every later fold can fit its own preprocessing. "
        "Read PIN and Deed No. as strings to preserve leading zeros. Reproduce with `python prepare_sales.py`.",
    ]
    (OUT / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
