"""Evaluate the locked refit or summarize the full-cohort feature-removal checkpoints."""
import json
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from finish_project import FINAL, JOBS, ROOT, sales, predict_chunks, save_json
from benchmark_baselines import score


def evaluate():
    test=sales(["test"])
    b=joblib.load(FINAL/"winner.joblib")
    assert b["fit_sales"]==409740
    test["Predicted"]=predict_chunks(b,test)
    test["Actual"]=test["Sale Price"]
    test["Error"]=test.Predicted-test.Actual
    tau=json.loads((FINAL/"calibration.json").read_text())["absolute_log_gap_p95"]
    test["Lower"]=test.Predicted*np.exp(-tau)
    test["Upper"]=test.Predicted*np.exp(tau)
    test["Flagged"]=~test.Actual.between(test.Lower,test.Upper)
    test["Quarter"]=test["Sale Date"].str[:4]+" Q"+(((test["Sale Month"]-1)//3)+1).astype(int).astype(str)
    test["Price segment"]=np.select([test.Actual<=48000,test.Actual>=532500],["Low","High"],"Middle")
    cols=["Deed No.","Sale Date","Town Code","Property Class","Price segment","Actual","Predicted","Error","Lower","Upper","Flagged"]
    test[cols].to_csv(FINAL/"held_out_predictions.csv.gz",index=False)
    out=[]
    def append(field,key,df):
        out.append(dict(field=field,group=key,flagged=int(df.Flagged.sum()),
                        coverage=(~df.Flagged).mean(),**score(df.Actual,df.Predicted)))
    append("Overall","All",test)
    for group in ["Price segment","Town Code","Property Class","Quarter"]:
        for label,part in test.groupby(group):
            append(group,label,part)
    pd.DataFrame(out).to_csv(FINAL/"held_out_metrics.csv",index=False)
    example=test[test["Building Square Feet"].between(400,6000)&test.Bedrooms.between(1,8)].sample(12,random_state=42)
    example[b["features"]+["Actual","Predicted"]].to_json(FINAL/"examples.json",orient="records",double_precision=14)
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout="constrained")
    axis=axes[0,0]
    axis.hexbin(test.Actual,test.Predicted,xscale="log",yscale="log",bins="log",gridsize=60,mincnt=1)
    lo=min(test.Actual.min(),test.Predicted.min())
    hi=max(test.Actual.max(),test.Predicted.max())
    axis.plot([lo,hi],[lo,hi],color="darkorange",lw=1)
    axis.set(xlabel="Observed sale (USD)",ylabel="Estimated sale (USD)",title="2019 held-out sales · final refit")
    geo=test.dropna(subset=["Latitude","Longitude"])
    ax=axes[0,1]
    hb=ax.hexbin(geo.Longitude,geo.Latitude,C=geo.Error/1000,reduce_C_function=np.median,
                 mincnt=5,gridsize=38,cmap="RdBu_r",vmin=-80,vmax=80)
    fig.colorbar(hb,ax=ax,label="Median predicted minus observed ($ thousands)")
    ax.set(xlabel="Longitude",ylabel="Latitude",title="Spatial errors · cells with at least five sales")
    monthly=test.groupby("Sale Month")[["Actual","Predicted"]].median()/1000
    monthly.plot(ax=axes[1,0],marker="o")
    axes[1,0].set(title="Monthly median prices",xlabel="Month of 2019",ylabel="USD (thousands)")
    seg=test.groupby("Price segment").Error.agg(lambda e:e.abs().mean()).reindex(["Low","Middle","High"])
    (seg/1000).plot.bar(ax=axes[1,1],rot=0,color="#365c82")
    axes[1,1].set(title="Absolute errors by price segment",ylabel="MAE ($ thousands)")
    fig.savefig(FINAL/"held_out_evaluation.png",dpi=150)
    plt.close(fig)


def summarize():
    base=pd.read_csv(ROOT/"stage4/metrics.csv").query("Split=='Validation' and Segment=='All'")
    base=base[base.Features.isin(["Original","Stage 3"])].set_index("Model")
    base=base.drop(["Global median","Neighbourhood median"])
    rows=[]
    for name,r in base.iterrows():
        rows.append(dict(Model=name,Features="All features",MAE_USD=r.MAE_USD,Change_USD=0))
        for g in ["location","size"]:
            a=json.loads((JOBS/f"{g}-{name}.json").read_text())
            assert a["train_sales"]==337093 and a["Sales"]==72647
            rows.append(dict(Model=name,Features="Without "+g,MAE_USD=a["MAE_USD"],Change_USD=a["MAE_USD"]-r.MAE_USD))
    df=pd.DataFrame(rows)
    df.to_csv(FINAL/"full_ablation.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout="constrained")
    df[df.Features!="All features"].pivot(index="Model",columns="Features",values="Change_USD").div(1000).plot.barh(ax=axes[0])
    axes[0].set(xlabel="Change in validation MAE ($ thousands)",title="Full-cohort feature removal")
    for name in base.index:
        a=pd.read_csv(JOBS/f"location-{name}-bands.csv")
        axes[1].plot(a.actual/1000,a.predicted/1000,marker=".",label=name)
    limits=axes[1].get_xlim()
    axes[1].plot(limits,limits,color="grey",ls="--")
    axes[1].set(title="Location removed · 2018 price deciles",xlabel="Observed median ($ thousands)",ylabel="Predicted median ($ thousands)")
    axes[1].legend(fontsize=8)
    fig.savefig(FINAL/"full_ablation.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",choices=["evaluate","summarize"])
    job=parser.parse_args().job
    start=time.perf_counter()
    {"evaluate":evaluate,"summarize":summarize}[job]()
    save_json(JOBS/f"{job}.json",dict(job_seconds=time.perf_counter()-start))
