"""Local finalization jobs. Run each CLI command independently, see RUN_PROJECT.md."""
import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from threadpoolctl import threadpool_limits

from benchmark_baselines import score
from benchmark_trees import design, estimators
from prepare_sales import CATEGORIES, FEATURES, NUMERIC, ROOT, model_frame
from valuation import predict

FINAL = ROOT / "final"
CACHE = ROOT / ".final-cache"
JOBS = FINAL / "jobs"
GROUPS = {
    "location": {"Longitude", "Latitude", "Town Code", "Neighborhood Code", "Census Tract",
                 "Floodplain", "Road Proximity", "O'Hare Noise"},
    "size": {"Building Square Feet", "Land Square Feet", "Rooms", "Bedrooms", "Full Baths", "Half Baths"},
}


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def sales(splits):
    columns = FEATURES + ["Deed No.", "Sale Date", "Sale Price", "split"]
    chunks = pd.read_csv(ROOT/"stage2/sales.csv.gz", usecols=columns,
                         dtype=dict.fromkeys(CATEGORIES+["Deed No."], str), chunksize=40000)
    df = pd.concat([c[c.split.isin(splits) & c["Sale Price"].gt(1)] for c in chunks], ignore_index=True)
    assert df["Deed No."].is_unique
    for split, first, last, count in [("train",2013,2017,337093),("validation",2018,2018,72647),("test",2019,2019,68257)]:
        if split in splits:
            part = df[df.split==split]
            assert len(part)==count and part["Sale Year"].between(first,last).all()
    return df


def bounds_and_bins(matrix):
    edges = []
    for col in matrix.T:
        unique = np.unique(col)
        edges.append(unique[:-1] if len(unique)<=64 else np.unique(np.quantile(col,np.arange(1,64)/64)))
    return edges


def bin_matrix(matrix, edges):
    bins = np.empty(matrix.shape, dtype=np.uint8)
    for j,e in enumerate(edges):
        bins[:,j] = np.searchsorted(e,matrix[:,j])
    return bins


def original():
    return joblib.load(ROOT/"stage4/winner.joblib")


def prepare():
    # Independently replay the saved 2018 winner before using its residuals.
    b = original()
    metrics = pd.read_csv(ROOT/"stage4/metrics.csv")
    leaderboard = metrics.query("Split=='Validation' and Segment=='All'").sort_values("MAE_USD")
    first = leaderboard.iloc[0]
    if (first.Model, first.Features) != ("XGBoost", "Original") or b["pca"] is not None:
        raise ValueError(f"Fresh benchmark selected {first.Model} ({first.Features}). Published refit requires XGBoost (Original). Inspect stage4/metrics.csv before continuing.")
    data = sales(["train","validation"])
    tr = data[data.split=="train"]
    val = data[data.split=="validation"]
    enc = b["encoder"]
    for name,part in [("train",tr),("validation",val)]:
        x = np.empty((len(part),len(b["edges"])),np.uint8)
        for i in range(0,len(part),10000):
            chunk = part.iloc[i:i+10000]
            f = frame_from_bundle(b,chunk)
            x[i:i+len(chunk)] = bin_matrix(enc.transform(f).astype("float32"),b["edges"])
        np.save(CACHE/f"{name}.npy",x)
        np.save(CACHE/f"{name}_price.npy",part["Sale Price"].to_numpy())
    cats = enc.named_transformers_["categories"]
    names = list(enc.transformers_[0][2]) + list(cats.get_feature_names_out(CATEGORIES))
    assert len(names)==len(b["edges"])
    save_json(CACHE/"columns.json",names)
    pv = predict_chunks(b,val)
    assert np.isclose(np.abs(val["Sale Price"]-pv).mean(),first.MAE_USD,rtol=1e-6)
    residuals = np.abs(np.log(val["Sale Price"]/pv))
    val[["Deed No.","Sale Date","Sale Price"]].assign(Predicted=pv,Absolute_log_gap=residuals).to_csv(
        FINAL/"calibration_sales.csv.gz",index=False)
    save_json(FINAL/"calibration.json",dict(absolute_log_gap_p95=float(residuals.quantile(.95)),
        validation_sales=len(val),fit_years="2013–2017",calibration_year=2018,source="Stage 4 locked XGBoost"))
    parameters = b["model"].get_params()
    parameters["missing"] = "NaN"
    save_json(FINAL/"settings.json",dict(winner="XGBoost",representation="Original",params=parameters,
        features=FEATURES,target="log nominal USD",rare_category_limit=12,maximum_bins=64,
        imputation="training global medians and missing indicators",validation_mae=first.MAE_USD))


def frame_from_bundle(b, data):
    num = data[NUMERIC]
    return pd.concat([num.fillna(b["medians"]),num.isna().astype(float).add_suffix(" missing"),
                      data[CATEGORIES].fillna("Missing")],axis=1)


def predict_chunks(b, data):
    return np.concatenate([predict(b,data.iloc[i:i+5000]) for i in range(0,len(data),5000)])


def ablation(group, name):
    removed = GROUPS[group]
    y = np.load(CACHE/"train_price.npy")
    v = np.load(CACHE/"validation_price.npy")
    if name in {"Core OLS","Ridge"}:
        data = sales(["train","validation"])
        tr = data[data.split=="train"]
        frames = [model_frame(tr,part,False) for part in (tr,data[data.split=="validation"])]
        nums = list(frames[0].columns.difference(CATEGORIES))
        cats = CATEGORIES
        if name=="Core OLS":
            nums = ["Building Square Feet","Building Square Feet missing","Land Square Feet","Age"]
            cats = ["Property Class","Town Code"]
        _,(x,z) = design(frames,[c for c in nums if c.removesuffix(" missing") not in removed],
                         [c for c in cats if c not in removed],drop="first" if name=="Core OLS" else None)
        model = LinearRegression() if name=="Core OLS" else Ridge(alpha=10,solver="lsqr",tol=1e-6)
    else:
        names=json.loads((CACHE/"columns.json").read_text())
        keep=[i for i,c in enumerate(names) if c.removesuffix(" missing") not in removed
              and not any(c.startswith(field+"_") for field in removed)]
        assert 0<len(keep)<len(names)
        x,z=[np.load(CACHE/f"{s}.npy",mmap_mode="r")[:,keep] for s in ["train","validation"]]
        model=next(m for n,h,m in estimators() if n==name and (n!="Decision Tree" or h==14))
    start=time.perf_counter()
    model.fit(x,np.log(y))
    seconds=time.perf_counter()-start
    pv=np.exp(np.clip(model.predict(z),np.log(y.min()),np.log(y.max())))
    # Retain observed-versus-predicted diagnostics for each model, using identical validation sales.
    bands=pd.qcut(v,10,duplicates="drop")
    diagnostics=pd.DataFrame({"price_band":bands,"Actual":v,"Predicted":pv,"Absolute_error":np.abs(v-pv)})
    diagnostics.groupby("price_band",observed=True).agg(sales=("Actual","size"),actual=("Actual","median"),
        predicted=("Predicted","median"),mae=("Absolute_error","mean")).to_csv(JOBS/f"{group}-{name}-bands.csv")
    return dict(group=group,model=name,fit_seconds=seconds,train_sales=len(y),**score(v,pv))


def refit():
    b=original()
    data=sales(["train","validation"])
    frame=model_frame(data,data,False)
    encoder=clone(b["encoder"])
    matrix=encoder.fit_transform(frame).astype("float32")
    del frame
    edges=bounds_and_bins(matrix)
    x=bin_matrix(matrix,edges)
    del matrix
    y=np.log(data["Sale Price"])
    model=clone(b["model"])
    start=time.perf_counter()
    model.fit(x,y)
    fit=time.perf_counter()-start
    bundle=dict(b,model=model,encoder=encoder,medians=data[NUMERIC].median(),edges=edges,
                log_bounds=(y.min(),y.max()),fit_sales=len(data),fit_years="2013–2018")
    temp=FINAL/"winner.tmp"
    joblib.dump(bundle,temp,compress=2)
    temp.replace(FINAL/"winner.joblib")
    return dict(fit_sales=len(data),matrix_columns=x.shape[1],fit_seconds=fit)


def imputation():
    from prepare_sales import compare
    df=sales(["train","validation"])
    compare(df[df.split=="train"],df[df.split=="validation"]).to_csv(FINAL/"eligible_imputation.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",choices=["prepare","ablate","refit","imputation"])
    parser.add_argument("--group",choices=GROUPS)
    parser.add_argument("--model",choices=["Decision Tree","Random Forest","AdaBoost","Gradient Boosting","XGBoost","Ridge","Core OLS"])
    args=parser.parse_args()
    JOBS.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    start=time.perf_counter()
    with threadpool_limits(limits=4):
        if args.job=="ablate":
            result=ablation(args.group,args.model)
            key=f"{args.group}-{args.model}"
        else:
            result={"prepare":prepare,"imputation":imputation,"refit":refit}[args.job]() or {}
            key=args.job
    result["job_seconds"]=time.perf_counter()-start
    save_json(JOBS/f"{key}.json",result)
    print(key,result,flush=True)
