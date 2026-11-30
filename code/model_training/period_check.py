"""Measure period drift for the original frozen benchmark winner."""
import time
import pandas as pd
from finish_project import FINAL, JOBS, original, predict_chunks, sales, score, save_json


if __name__=="__main__":
    start=time.perf_counter()
    df=sales(["train","validation","test"])
    b=original()
    rows=[]
    for split,part in df.groupby("split",sort=False):
        estimate=predict_chunks(b,part)
        rows.append(dict(period=split,price_median=part["Sale Price"].median(),
                         price_skewness=part["Sale Price"].skew(),
                         **score(part["Sale Price"],estimate)))
    pd.DataFrame(rows).to_csv(FINAL/"benchmark_periods.csv",index=False)
    save_json(JOBS/"period_check.json",dict(job_seconds=time.perf_counter()-start))
