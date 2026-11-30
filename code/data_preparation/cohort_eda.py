"""Generate descriptive evidence for the final eligible Cook County cohort.

Usage: python code/data_preparation/cohort_eda.py --prepared PATH/TO/stage2/sales.csv.gz
The default raw file is data/export.csv. Both inputs must come from the same release.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.linear_model import LinearRegression

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "code/data_preparation"))
from prepare_sales import CATEGORIES, FEATURES, NUMERIC

DATA = PROJECT / "data/eda"
FIG = PROJECT / "report"
BLUE, GOLD, TEAL = "#285273", "#b96a24", "#16746e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.labelcolor": "#283f50", "figure.facecolor": "white"})


def save(frame, name):
    frame.to_csv(DATA / (name + ".csv"), float_format="%.12g")


def finish(fig, name):
    fig.savefig(FIG / ("eda_" + name + ".png"), dpi=210, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def raw_counts(path):
    seen = set()
    n = 0
    # Encode parsed field boundaries unambiguously; avoid retaining the whole raw table.
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        width = len(next(reader))
        for row in reader:
            assert len(row) == width and all("\x00" not in field for field in row)
            seen.add(sha256("\x00".join(row).encode()).digest())
            n += 1
    return width, n, len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=PROJECT / "data/export.csv")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True, parents=True)
    width, nraw, nunique = raw_counts(args.raw)
    typed = {k: "category" for k in CATEGORIES + ["split"]}
    typed.update({"PIN": str, "Deed No.": str})
    data = pd.read_csv(args.prepared, dtype=typed, low_memory=False)
    assert data["Deed No."].is_unique and not data.duplicated(["PIN", "Sale Date"]).any()
    assert data["Sale Price"].min() == 1
    save(data.groupby("split", observed=True)["Sale Price"].agg(
        positive_sales="size", one_dollar=lambda s: (s == 1).sum()), "nominal")
    npositive = len(data)
    d = data.loc[data["Sale Price"] > 1].copy()
    del data
    save(pd.Series({"raw_columns": width, "raw_rows": nraw, "distinct_raw_rows": nunique,
                    "prepared_positive": npositive, "eligible_sales": len(d),
                    "distinct_parcels": d.PIN.nunique()}, name="count"), "cohort")
    by_split = {k: g for k, g in d.groupby("split", observed=True)}
    train = by_split["train"]
    pairs = []
    for label, prior, later in [("training to validation", ["train"], "validation"),
                                ("training to test", ["train"], "test"),
                                ("training + validation to test", ["train", "validation"], "test")]:
        old = pd.concat([by_split[k].PIN for k in prior])
        part = by_split[later]
        repeat = part.loc[part.PIN.isin(old)]
        pairs.append([label, len(part), part.PIN.nunique(), len(repeat), repeat.PIN.nunique()])
    save(pd.DataFrame(pairs, columns=["comparison","sales","parcels","repeat_sales","repeat_parcels"]).set_index("comparison"), "repeat")
    price = train["Sale Price"]
    annual = d.groupby("Sale Year")["Sale Price"].agg(sales="size", median="median",
                p25=lambda x: x.quantile(.25), p75=lambda x: x.quantile(.75))
    save(annual, "annual")
    save(price.quantile([0,.01,.1,.25,.5,.75,.9,.99,1]).rename("training_price"), "price_quantiles")
    low = []
    for label, part in {**by_split, "all": d}.items():
        s = part["Sale Price"]
        low.append([label, len(s), s.between(2,100).sum(), s.between(2,1000).sum(), (s==10).sum(), (s==100).sum()])
    save(pd.DataFrame(low, columns=["split","sales","2_to_100","2_to_1000","exactly_10","exactly_100"]).set_index("split"),"low_prices")
    fig, ax = plt.subplots(1,2,figsize=(7.2,2.6),layout="constrained")
    ax[0].hist(price[price<=price.quantile(.99)] / 1000,bins=45,color=BLUE)
    ax[0].set(title="Price through the 99th percentile",xlabel="Sale price ($ thousands)",ylabel="Sales (thousands)")
    ax[1].hist(np.log10(price),bins=60,color=TEAL)
    ax[1].set(title="Entire training price range",xlabel="Sale price (USD, logarithmic scale)",xticks=[1,2,3,4,5,6,7,8],xticklabels=["10","100","1k","10k","100k","1m","10m","100m"])
    for a in ax:
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x/1000:g}"))
    finish(fig,"price")
    fig, ax = plt.subplots(1,2,figsize=(7.2,2.5),layout="constrained")
    x = annual.index.astype(int)
    ax[0].bar(x,annual.sales/1000,color=[BLUE]*5+[GOLD,TEAL])
    ax[0].set(title="Eligible annual sales",ylabel="Sales (thousands)")
    ax[1].fill_between(x,annual.p25/1000,annual.p75/1000,color="#d3e5e1",label="Middle 50%")
    ax[1].plot(x,annual["median"]/1000,color=TEAL,marker="o",label="Median")
    ax[1].set(title="Annual sale-price distribution",ylabel="Price ($ thousands)")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.set_xticks(x, [str(v)[2:] for v in x])
        a.set_xlabel("Sale year (2013–2019)")
    finish(fig,"annual")
    grouping = {}
    for key in ["Property Class","Town Code"]:
        table = train.groupby(key, observed=True)["Sale Price"].agg(sales="size", median="median").sort_values("sales",ascending=False)
        grouping[key] = table
        save(table,"classes" if key=="Property Class" else "towns")
    geo = train.dropna(subset=["Longitude","Latitude"])
    save(pd.Series({"training_sales": len(train), "mappable_sales":len(geo),
                    "township_neighborhood_pairs": len(train[["Town Code","Neighborhood Code"]].drop_duplicates())}, name="count"),"geography")
    fig, ax = plt.subplots(1,2,figsize=(7.2,3.35),layout="constrained",gridspec_kw={"width_ratios":[1,1.25]})
    hb = ax[0].hexbin(geo.Longitude,geo.Latitude,C=geo["Sale Price"]/1000,reduce_C_function=np.median,
        gridsize=35,mincnt=10,cmap="viridis",vmin=50,vmax=550)
    ax[0].set(title="Median price by location",xlabel="Longitude",ylabel="Latitude",aspect=1/np.cos(np.deg2rad(41.8)))
    fig.colorbar(hb,ax=ax[0],orientation="horizontal",label="Median ($ thousands)",pad=.13,extend="both",shrink=.85)
    cls = grouping["Property Class"].head(8).iloc[::-1]
    ax[1].barh(cls.index.astype(str),cls["median"]/1000,color=BLUE)
    for idx,(_,row) in enumerate(cls.iterrows()):
        ax[1].text(row["median"]/1000+5,idx,f"{row.sales:,.0f}",va="center",fontsize=8)
    ax[1].set(xlim=(0,cls["median"].max()/1000*1.32),title="Eight most frequent classes",xlabel="Median price ($ thousands)",ylabel="Assessor class code")
    finish(fig,"geography")
    miss = train[FEATURES].isna()
    save(miss.mean().sort_values(ascending=False).rename("missing_fraction"),"missing_features_train")
    for key,outname in [("Sale Year","year"),("Property Class","class"),("Town Code","town")]:
        subset = d if key=="Sale Year" else train
        rate = subset[FEATURES].isna().groupby(subset[key],observed=True).mean()
        rate.insert(0,"sales",subset.groupby(key,observed=True).size())
        save(rate,"missing_by_"+outname)
    cols = ["Building Square Feet","Rooms","Bedrooms","Number of Units","Percent Ownership","Condition, Desirability and Utility"]
    keys = ["Property Class","Town Code","Sale Year"]
    fig, ax = plt.subplots(1,3,figsize=(7.3,3.3),layout="constrained",sharey=True)
    for a,key in zip(ax,keys):
        subset = d if key=="Sale Year" else train
        groups = sorted(subset[key].unique()) if key=="Sale Year" else grouping[key].head(6).index
        fr = subset[cols].isna().groupby(subset[key],observed=True).mean().reindex(groups)
        h = a.imshow(fr.T*100,aspect="auto",vmin=0,vmax=100,cmap="Blues")
        a.set_xticks(range(len(groups)), [str(int(x))[-2:] if key=="Sale Year" else str(x) for x in groups], rotation=45,ha="right")
        a.set_title(key)
    ax[0].set_yticks(range(len(cols)),["Building area","Rooms","Bedrooms","Unit count","Ownership","Condition index"])
    fig.colorbar(h,ax=ax,orientation="horizontal",fraction=.10,shrink=.65,label="Share of sales missing the field (%)")
    finish(fig,"missing")
    fields = ["Building Square Feet","Rooms","Bedrooms","Full Baths","Half Baths","Land Square Feet","Age"]
    corr = train[fields].corr()
    save(corr,"correlations")
    save(train[fields].notna().astype(int).T.dot(train[fields].notna().astype(int)), "correlation_counts")
    matrix = train[fields].fillna(train[fields].median())
    vif = {}
    for field in fields:
        other = matrix.drop(columns=field)
        r2 = LinearRegression().fit(other,matrix[field]).score(other,matrix[field])
        vif[field] = 1/(1-r2)
    save(pd.Series(vif,name="VIF"),"vif")
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.2),layout="constrained",gridspec_kw={"width_ratios":[1.2,1]})
    short=["Bldg","Rooms","Beds","Full","Half","Land","Age"]
    h=ax[0].imshow(corr,cmap="RdBu_r",vmin=-1,vmax=1)
    ax[0].set(xticks=range(7),xticklabels=short,yticks=range(7),yticklabels=short,title="Pearson correlation")
    ax[0].tick_params(axis="x",labelrotation=45)
    fig.colorbar(h,ax=ax[0],fraction=.055,pad=.03)
    present=train.dropna(subset=["Building Square Feet"])
    binned = present.groupby(pd.qcut(present["Building Square Feet"],10,duplicates="drop"),observed=True).agg(
        sqft=("Building Square Feet","median"),median=("Sale Price","median"),
        p25=("Sale Price",lambda v:v.quantile(.25)),p75=("Sale Price",lambda v:v.quantile(.75)),sales=("Sale Price","size"))
    save(binned,"area_deciles")
    ax[1].fill_between(binned.sqft,binned.p25/1000,binned.p75/1000,color="#d3e5e1")
    ax[1].plot(binned.sqft,binned["median"]/1000,color=TEAL,marker="o",markersize=3)
    ax[1].set(title="Price by building-area decile",xlabel="Median recorded area (sq ft)",ylabel="Price ($ thousands)")
    finish(fig,"features")
    print("Verified cohort and generated figures and tables for",len(d),"eligible sales.")


if __name__=="__main__":
    main()

