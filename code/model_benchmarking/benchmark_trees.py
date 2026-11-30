"""Run python benchmark_trees.py after Stage 3. Requires sklearn, pandas, matplotlib and xgboost."""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from benchmark_baselines import NEIGHBOURHOOD, score
from prepare_sales import ROOT, FEATURES, CATEGORIES, NUMERIC, model_frame

if (ROOT / ".stage4-deps").exists():
    sys.path.insert(0, str(ROOT / ".stage4-deps"))
from xgboost import XGBRegressor

OUT = ROOT / "stage4"
SEED = 42


def design(frames, numeric, categories, **options):
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore", **options), categories),
    ])
    return encoder, [encoder.fit_transform(frames[0]), *[encoder.transform(f) for f in frames[1:]]]


def estimators():
    for depth in [4, 8, 14]:
        yield "Decision Tree", depth, DecisionTreeRegressor(max_depth=depth, min_samples_leaf=12, random_state=SEED)
    yield "Random Forest", 32, RandomForestRegressor(n_estimators=32, max_depth=18,
        min_samples_leaf=5, max_features=.65, max_samples=.35, n_jobs=4, random_state=SEED)
    yield "AdaBoost", 12, AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=5,
        min_samples_leaf=12, max_features=.65), n_estimators=12, learning_rate=.25, random_state=SEED)
    yield "Gradient Boosting", 65, GradientBoostingRegressor(n_estimators=65, max_depth=4,
        learning_rate=.1, subsample=.18, max_features=.65, min_samples_leaf=12, random_state=SEED)
    yield "XGBoost", 160, XGBRegressor(n_estimators=160, max_depth=7, learning_rate=.09,
        subsample=.8, colsample_bytree=.85, tree_method="hist", n_jobs=4, random_state=SEED)


def main():
    OUT.mkdir(exist_ok=True)
    columns = FEATURES + ["Sale Price", "Sale Date", "split", "Deed No."]
    data = pd.read_csv(ROOT / "stage2/sales.csv.gz", usecols=columns,
                       dtype=dict.fromkeys(CATEGORIES + ["Deed No."], str))
    parts = [data[(data.split == s) & (data["Sale Price"] > 1)] for s in ["train", "validation", "test"]]
    del data
    train, valid, test = parts
    assert train["Sale Date"].max() < valid["Sale Date"].min() <= valid["Sale Date"].max() < test["Sale Date"].min()
    frames = [model_frame(train, part, False) for part in parts]
    y, v, t = [part["Sale Price"].to_numpy() for part in parts]
    log_y = np.log(y)
    bounds = (log_y.min(), log_y.max())

    def dollars(log_pred):
        return np.exp(np.clip(log_pred, *bounds))

    numeric = list(frames[0].columns.difference(CATEGORIES))
    rows, curves, pending = [], [], []
    for name, cols, cats, model, options in [
        ("Core OLS", ["Building Square Feet", "Building Square Feet missing", "Land Square Feet", "Age"],
         ["Property Class", "Town Code"], LinearRegression(), {"drop": "first"}),
        ("Ridge", numeric, CATEGORIES, Ridge(alpha=10, solver="lsqr", tol=1e-6), {}),
    ]:
        _, matrices = design(frames, cols, cats, **options)
        model.fit(matrices[0], log_y)
        pending.append((name, "Stage 3", dollars(model.predict(matrices[1])), dollars(model.predict(matrices[2]))))
    del matrices
    med = np.median(y)
    local = train.groupby(NEIGHBOURHOOD)["Sale Price"].median()
    for name in ["Global median", "Neighbourhood median"]:
        pred = [np.full(len(p), med) if name == "Global median" else
                local.reindex(pd.MultiIndex.from_frame(p[NEIGHBOURHOOD])).fillna(med).to_numpy() for p in [valid, test]]
        pending.append((name, "Stage 3", *pred))

    # Keep high-cardinality dummy matrices bounded for dense, centred PCA.
    encoder, matrices = design(frames, numeric, CATEGORIES, max_categories=12, sparse_output=False, dtype=np.float32)
    matrices = [m.astype("float32", copy=False) for m in matrices]
    del frames
    pca = PCA(svd_solver="covariance_eigh").fit(matrices[0])
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    pd.DataFrame({"component": np.arange(1,len(cumulative)+1), "cumulative_variance": cumulative}).to_csv(OUT/"pca.csv", index=False)
    pcs = [np.ascontiguousarray((m - pca.mean_) @ pca.components_[:32].T) for m in matrices]
    probes = []
    for k in [8, 16, 32]:
        probe = DecisionTreeRegressor(max_depth=8,min_samples_leaf=12,random_state=SEED).fit(pcs[0][:,:k], log_y)
        probes.append((k, cumulative[k-1], np.mean(np.abs(v - dollars(probe.predict(pcs[1][:,:k]))))))
    pd.DataFrame(probes,columns=["components","variance_fraction","validation_MAE"]).to_csv(OUT/"pca_selection.csv",index=False)
    k = min(probes,key=lambda p:p[2])[0]
    best = np.inf
    winner = None
    for representation, xs in [("Original",matrices),(f"PCA {k}",[p[:,:k] for p in pcs])]:
        # Quantile bins reduce the cost of split searches on dense principal components.
        edges = []
        for column in xs[0].T:
            unique = np.unique(column)
            edges.append(unique[:-1] if len(unique) <= 64 else np.unique(np.quantile(column, np.arange(1,64)/64)))
        binned = []
        for matrix in xs:
            bins = np.empty(matrix.shape, dtype=np.uint8)
            for j, thresholds in enumerate(edges):
                bins[:, j] = np.searchsorted(thresholds, matrix[:, j], side="left")
            binned.append(bins)
        depth_candidates = []
        for name, setting, model in estimators():
            model.fit(binned[0], log_y)
            vp = dollars(model.predict(binned[1]))
            tp = dollars(model.predict(binned[2]))
            mae = np.mean(np.abs(v-vp))
            if name == "Decision Tree":
                curves.append((representation,name,setting,np.mean(np.abs(y-dollars(model.predict(binned[0])))),mae))
                depth_candidates.append((mae,vp,tp))
            else:
                pending.append((name,representation,vp,tp))
            if name in ["Gradient Boosting","AdaBoost","XGBoost"]:
                check = {1,setting//4,setting//2,setting}
                if name == "XGBoost":
                    stages = ((i,model.predict(binned[1],iteration_range=(0,i))) for i in sorted(check))
                else:
                    stages = enumerate(model.staged_predict(binned[1]),1)
                for i, pred in stages:
                    if i in check:
                        curves.append((representation,name,i,np.nan,np.mean(np.abs(v-dollars(pred)))))
            if mae < best:
                best = mae
                winner = (name, representation, setting)
                joblib.dump(dict(model=model,encoder=encoder,medians=train[NUMERIC].median(),
                    pca=pca if representation.startswith("PCA") else None,components=k,edges=edges,
                    features=FEATURES,numeric=NUMERIC,categories=CATEGORIES,log_bounds=bounds), OUT/"winner.joblib",compress=2)
            print(representation,name,setting,round(mae),flush=True)
        _, vp, tp = min(depth_candidates,key=lambda a:a[0])
        pending.append(("Decision Tree",representation,vp,tp))
    # Use 2019 labels only after all model and representation choices have been made.
    low, high = np.quantile(y,[.1,.9])
    for name, rep, vp, tp in pending:
        for split,actual,pred in [("Validation",v,vp),("Test",t,tp)]:
            for segment,mask in [("All",np.ones(len(actual),bool)),("Low",actual<=low),("High",actual>=high)]:
                rows.append(dict(Model=name,Features=rep,Split=split,Segment=segment,**score(actual[mask],pred[mask])))
        if (name,rep)==winner[:2]:
            pd.DataFrame({"Deed No.":test["Deed No."],"Actual":t,"Predicted":tp}).to_csv(OUT/"winner_test_predictions.csv.gz",index=False)
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/"metrics.csv",index=False)
    curves=pd.DataFrame(curves,columns=["Features","Model","depth_or_round","Train_MAE","Validation_MAE"])
    curves.to_csv(OUT/"learning_curves.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout="constrained")
    axes[0].plot(np.arange(1,len(cumulative)+1),cumulative)
    axes[0].scatter(k,cumulative[k-1])
    axes[0].set(xlabel="Principal components",ylabel="Cumulative explained variance")
    for rep,g in curves.groupby("Features"):
        tree=g[g.Model=="Decision Tree"]
        for split in ["Train","Validation"]:
            axes[1].plot(tree.depth_or_round,tree[split+"_MAE"],marker="o",label=f"{rep} {split}")
        for model,b in g[g.Model!="Decision Tree"].groupby("Model"):
            axes[2].plot(b.depth_or_round,b.Validation_MAE,label=f"{rep} {model}")
    axes[1].set(xlabel="Tree depth",ylabel="MAE (USD)")
    axes[2].set(xlabel="Boosting round",ylabel="2018 MAE (USD)")
    for ax in axes[1:]: ax.legend(fontsize=7)
    fig.savefig(OUT/"diagnostics.png",dpi=140)
    plt.close(fig)
    summary=scores[scores.Segment=="All"].pivot(index=["Model","Features"],columns="Split",values="MAE_USD").sort_values("Validation")
    lines=["# Stage 4 · Cook County model benchmark","",
           f"Fit on {len(y):,} sales in 2013–2017. Choose by MAE on {len(v):,} sales in 2018. Evaluate the frozen fits on {len(t):,} sales in 2019. All sale prices exceed $1.",
           "",f"Selected tree model: {winner[0]}, {winner[1]} features, setting {winner[2]} (depth for a single tree, rounds or trees for ensembles).",
           "",f"PCA retained {k} of {len(cumulative)} components ({cumulative[k-1]:.1%} of training variance), chosen from 8, 16 and 32 using a depth-8 validation tree.",
           "", "Both tree variants use identical log targets and training-fitted preprocessing. Numeric fields are standardized; one-hot indicators are centred by PCA. The tree encoder groups rare category levels to at most 12 columns per field. Both representations use at most 64 quantile bins per feature, fitted on training sales. Repeated quantiles can collapse bins. Stage 3 reference models keep their original preprocessing.",
           "", "| Model | Features | 2018 MAE (USD) | 2019 MAE (USD) |","|---|---|---:|---:|",
           *[f"| {n} | {r} | {row.Validation:,.0f} | {row.Test:,.0f} |" for (n,r),row in summary.iterrows()],
           "",f"metrics.csv includes price-scale and log-scale results and training-defined price tails (≤ ${low:,.0f} and ≥ ${high:,.0f}). "
           "The historical data still have within-year timing uncertainty. Fixed ensemble budgets limit conclusions about fully tuned models.",
           "", "Reproduce with `python benchmark_trees.py`. The model bundle stores the selected estimator and its fitted preprocessing parameters."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
