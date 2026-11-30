"""Supplementary matched Ridge comparison in the tree benchmark's feature space."""
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from finish_project import FINAL, JOBS, sales, original, frame_from_bundle, score, save_json


def run():
    bundle=original()
    data=sales(["train","validation","test"])
    matrices=[]
    targets=[]
    for split in ["train","validation","test"]:
        part=data[data.split==split]
        matrices.append(bundle["encoder"].transform(frame_from_bundle(bundle,part)).astype(np.float32))
        targets.append(part["Sale Price"].to_numpy())
    y=np.log(targets[0])
    pca=PCA(n_components=32,svd_solver="covariance_eigh").fit(matrices[0])
    rows=[]
    for label in ["Original","PCA 32"]:
        x,v,t=matrices if label=="Original" else [pca.transform(m) for m in matrices]
        model=Ridge(alpha=10,solver="lsqr",tol=1e-6).fit(x,y)
        for split,actual,future in zip(["Validation","Test"],targets[1:],[v,t]):
            prediction=np.exp(np.clip(model.predict(future),y.min(),y.max()))
            rows.append(dict(Model="Ridge",Features=label,Split=split,**score(actual,prediction)))
    pd.DataFrame(rows).to_csv(FINAL/"ridge_pca.csv",index=False)


if __name__=="__main__":
    start=time.perf_counter()
    with threadpool_limits(limits=3):
        run()
    save_json(JOBS/"linear_pca.json",dict(job_seconds=time.perf_counter()-start))
