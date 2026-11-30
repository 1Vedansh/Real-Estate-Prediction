"""Recreate report figures, benchmark tables and an exploratory chronological calibration check."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REPORT = ROOT / "report"
COLORS = {"Decision Tree":"#546fa4","Random Forest":"#387154","AdaBoost":"#a56818",
          "Gradient Boosting":"#916091","XGBoost":"#007780","Ridge":"#b34c32","Core OLS":"#566377"}

def comparison_chart():
    metrics = pd.read_csv(DATA / "tree_metrics.csv").query("Split=='Validation' and Segment=='All'")
    study = pd.read_csv(DATA / "full_ablation.csv")
    for name, group in study.groupby("Model"):
        base = group.loc[group.Features=="All features","MAE_USD"].item()
        assert np.allclose(group.MAE_USD-base, group.Change_USD)
        reference=metrics[(metrics.Model==name)&~metrics.Features.str.startswith("PCA")].iloc[0]
        assert np.isclose(reference.MAE_USD,base)
    for title,table,left,right,file in [
        ("Validation MAE (thousands of USD)", metrics[metrics.Features!="Stage 3"].pivot(index="Model",columns="Features",values="MAE_USD"),"Original","PCA 32","representation"),
        ("Increase in validation MAE (thousands of USD)",study.pivot(index="Model",columns="Features",values="Change_USD"),"Without size","Without location","removal")]:
        table=table.sort_values(right)
        fig,ax=plt.subplots(figsize=(7.2,3.25))
        for i,(name,row) in enumerate(table.iterrows()):
            a,b=row[left]/1000,row[right]/1000
            ax.plot([a,b],[i,i],color=COLORS[name],lw=2)
            ax.scatter(a,i,color=COLORS[name],s=45)
            ax.scatter(b,i,edgecolor=COLORS[name],facecolor="white",s=45,zorder=3)
            for x,dx,align in [(a,-6,"right"),(b,6,"left")]:
                ax.annotate(f"{x:.1f}",(x,i),xytext=(dx,0),textcoords="offset points",va="center",ha=align,fontsize=9)
        ax.set_yticks(range(len(table)),table.index)
        ax.set_xlabel(title)
        ax.margins(x=.17,y=.16)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.15);ax.tick_params(axis="y",length=0)
        for fill, label in [("#304758",left),("white",right)]:
            ax.scatter([],[],s=42,facecolor=fill,edgecolor="#304758",label=label)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,frameon=False)
        fig.tight_layout();fig.savefig(REPORT/(file+".png"),dpi=200,bbox_inches="tight");plt.close(fig)

def benchmark_tables():
    main=pd.read_csv(DATA/"tree_metrics.csv").query("Segment=='All'")
    ridge=pd.read_csv(DATA/"ridge_pca.csv")
    for split,year in [("Validation",2018),("Test",2019)]:
        rows=main[main.Split==split].copy()
        rows["Features"]=rows.Features.replace({"Stage 3":"Reference"})
        rows=pd.concat([rows,ridge[ridge.Split==split].assign(Model="Ridge (matched)")])
        lines=[]
        for r in rows.sort_values(["Features","MAE_USD"]).itertuples():
            cells = [r.Model, r.Features, f"{r.MAE_USD:,.0f}", f"{r.RMSE_USD:,.0f}",
                     f"{r.R2:.3f}", f"{r.Median_APE_pct:.1f}", f"{r.Log_RMSE:.3f}"]
            if r.Features == "Original" and r.Model in ("XGBoost", "Random Forest"):
                cells = [r"\textbf{" + cell + "}" for cell in cells]
            lines.append(" & ".join(cells) + r" \\")
        header = r"\begin{center}\small\setlength{\tabcolsep}{4pt}\begin{tabular}{llrrrrr}\toprule Model & Inputs & MAE (\$)&RMSE (\$)&$R^2$&MdAPE (\%)&Log RMSE\\\midrule"
        footer = r"\bottomrule\end{tabular}\end{center}"
        (REPORT/f"metrics-{year}.tex").write_text("\n".join([header, *lines, footer])+"\n",encoding="utf8")

def interval_comparison():
    c=pd.read_csv(DATA/"calibration_sales.csv.gz",parse_dates=["Sale Date"])
    t=pd.read_csv(DATA/"held_out_predictions.csv.gz")
    first=c["Sale Date"].dt.month.le(6)
    edges=np.quantile(c.loc[first,"Predicted"],[.25,.5,.75])
    bins=lambda x:np.searchsorted(edges,x,side="right")
    q=c[first].groupby(bins(c.loc[first,"Predicted"])).Absolute_log_gap.quantile(.95)
    fixed=c.Absolute_log_gap.quantile(.95)
    assert np.allclose(t.Lower,t.Predicted*np.exp(-fixed)) and np.allclose(t.Upper,t.Predicted*np.exp(fixed))
    rows=[]
    for year,df,actual in [("2018 H2",c[~first],"Sale Price"),("2019",t,"Actual")]:
        p=df.Predicted
        for method,threshold in [("H1 global",c.loc[first,"Absolute_log_gap"].quantile(.95)),
                                 ("H1 prediction quartiles",q.to_numpy()[bins(p)]),
                                 ("Published",fixed)]:
            if method=="Published" and year!="2019":continue
            lo,hi=p*np.exp(-threshold),p*np.exp(threshold)
            for label,mask in [("All",p.notna()),("Low",df[actual]<=48000),("High",df[actual]>=532500)]:
                rows.append([year,method,label,int(mask.sum()),df.loc[mask,actual].between(lo[mask],hi[mask]).mean(),(hi-lo)[mask].median()])
    out=pd.DataFrame(rows,columns=["period","method","segment","sales","coverage","median_width_usd"])
    out.to_csv(DATA/"interval_comparison.csv",index=False)
    print("H1/H2 counts",first.sum(),(~first).sum(),"edges",edges,"quartile q",q.values)
    print(out.to_string(index=False))

if __name__=="__main__":
    comparison_chart()
    benchmark_tables()
    interval_comparison()
