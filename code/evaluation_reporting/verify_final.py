"""Verify the refit, held-out predictions and pre-2019 calibration."""
import json
import math
import time
import numpy as np
import pandas as pd
from benchmark_baselines import score
from finish_project import FINAL, JOBS, sales, predict_chunks, save_json
from valuation import load_bundle
if __name__=="__main__":
    start=time.perf_counter()
    b=load_bundle()
    assert b["fit_sales"]==409740 and b["pca"] is None and b["model"].get_params()["n_estimators"]==160
    assert int(b["encoder"].named_transformers_["numeric"].n_samples_seen_)==409740
    fit=sales(["train","validation"])
    assert np.allclose(fit[b["numeric"]].median(),b["medians"],equal_nan=True)
    ordinal=list(b["encoder"].transformers_[0][2]).index("Sale Year")
    assert np.isclose(b["encoder"].named_transformers_["numeric"].mean_[ordinal],fit["Sale Year"].mean())
    del fit
    test=sales(["test"])
    p=pd.read_csv(FINAL/"held_out_predictions.csv.gz",dtype={"Deed No.":str})
    assert p["Deed No."].equals(test["Deed No."]) and np.array_equal(test["Sale Price"],p.Actual)
    assert np.allclose(p.Predicted,predict_chunks(b,test),rtol=1e-6)
    metrics=pd.read_csv(FINAL/"held_out_metrics.csv").iloc[0]
    for key,val in score(p.Actual,p.Predicted).items():
        assert np.isclose(val,metrics[key])
    c=pd.read_csv(FINAL/"calibration_sales.csv.gz",dtype={"Deed No.":str})
    tau=json.loads((FINAL/"calibration.json").read_text())["absolute_log_gap_p95"]
    assert len(c)==72647 and c["Sale Date"].str.startswith("2018").all()
    assert set(c["Deed No."]).isdisjoint(p["Deed No."])
    assert math.isclose(tau,np.quantile(abs(np.log(c["Sale Price"]/c.Predicted)),.95),rel_tol=1e-6)
    assert np.array_equal(p.Flagged,~p.Actual.between(p.Lower,p.Upper))
    save_json(JOBS/"verify.json", dict(job_seconds=time.perf_counter()-start, held_out_replayed=len(p), calibration_checked=len(c)))
    print("Held-out predictions, preprocessing, metrics and calibration verified.")
