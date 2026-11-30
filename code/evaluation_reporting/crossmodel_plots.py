"""Draw common-scale diagnostics from code/evaluation_reporting/crossmodel.py's matched predictions."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
from crossmodel import PACKAGE, MODELS

OUT = PACKAGE / "report"
INK = "#19374b"
BLUE = "#157a80"
ORANGE = "#b04c25"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK,
                     "axes.titlecolor": INK, "figure.facecolor": "white"})


def scatter_grid(test, luxury=False):
    observed = test.Actual
    low = 1e6 if luxury else 10 ** np.floor(np.log10(observed.min()))
    xmax = 10 ** (np.ceil(np.log10(observed.max()) * 2) / 2)
    subset = test[test.Actual >= low]
    ymin = 10 ** np.floor(np.log10(subset[MODELS].min().min()))
    ymax = max(xmax, 10 ** (np.ceil(np.log10(subset[MODELS].max().max()) * 2) / 2))
    if luxury:
        xedge = np.geomspace(low * .97, xmax, 65)
        yedge = np.geomspace(ymin * .97, ymax, 75)
    else:
        xedge = np.geomspace(low * .97, xmax, 95)
        yedge = np.geomspace(ymin * .97, ymax, 95)
    counts = [np.histogram2d(subset.Actual, subset[name], bins=(xedge, yedge))[0] for name in MODELS]
    norm = LogNorm(vmin=1, vmax=max(v.max() for v in counts))
    fig, axes = plt.subplots(3, 3, figsize=(9, 6.9), sharex=True, sharey=True, layout="constrained")
    for ax, name, count in zip(axes.flat, MODELS, counts):
        mesh = ax.pcolormesh(xedge, yedge, np.ma.masked_equal(count.T, 0), cmap="viridis", norm=norm,
                             shading="flat", rasterized=True)
        ax.plot([low, xmax], [low, xmax], color=ORANGE, lw=.85, linestyle="--")
        ax.set(xscale="log", yscale="log", xlim=(xedge[0], xmax), ylim=(yedge[0], ymax), title=name)
        xticks = [1e6, 2e6, 5e6, 1e7] if luxury else [10, 1e3, 1e5, 1e7]
        yticks = [1e3, 1e4, 1e5, 1e6, 1e7] if luxury else [10, 1e3, 1e5, 1e7]
        ax.set_xticks([v for v in xticks if xedge[0] <= v <= xmax])
        ax.set_yticks([v for v in yticks if yedge[0] <= v <= ymax])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda x, p: (f"{x/1e6:g}m" if x>=1e6 else f"{x/1e3:g}k" if x>=1000 else f"{x:g}")))
            axis.set_minor_locator(plt.NullLocator())
    fig.supxlabel("Observed 2019 sale price (USD, log scale)", fontsize=11)
    fig.supylabel("Predicted price (USD, log scale)", fontsize=11)
    fig.colorbar(mesh, ax=axes.ravel().tolist(), location="right", shrink=.7, label="Sales per cell")
    fig.savefig(OUT / ("crossmodel_luxury.png" if luxury else "crossmodel_predictions.png"), dpi=180)
    plt.close(fig)


def residual_grid(data):
    bins = [0, 48000, 100000, 150000, 200000, 300000, 400000, 532500, 750000, 1e6, 2e6, np.inf]
    labels = ["48k", "100k", "150k", "200k", "300k", "400k", "533k", "750k", "1m", "2m", ">2m"]
    fig, axes = plt.subplots(3, 3, figsize=(9, 6.8), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes.flat, MODELS):
        for year, color in [(2018, ORANGE), (2019, BLUE)]:
            d = data[data.Year == year]
            residual = (d[name] - d.Actual) / 1000
            band = pd.cut(d.Actual, bins=bins)
            q = residual.groupby(band, observed=False).quantile([.1,.5,.9]).unstack()
            x = np.arange(len(q))
            if year == 2019:
                ax.fill_between(x, q[.1], q[.9], color=color, alpha=.19, linewidth=0)
            ax.plot(x, q[.5], color=color, lw=1.5, linestyle="--" if year == 2018 else "-", label=str(year))
        ax.axhline(0, color=INK, linewidth=.7, alpha=.8)
        ax.set(title=name, yscale="symlog", ylim=(-5000,1000))
        ax.set_yscale("symlog", linthresh=50)
        ax.set_yticks([-3000,-1000,-300,-100,0,100,300])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xticks([0,3,6,8,10], [labels[i] for i in [0,3,6,8,10]])
    axes[0,0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.supxlabel("Observed price band, upper limit in USD (last band above $2m)", fontsize=11)
    fig.supylabel("Predicted minus observed (USD thousands, symmetric log scale)", fontsize=10)
    fig.savefig(OUT / "crossmodel_residuals.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(PACKAGE / "data/crossmodel_predictions.csv.gz")
    test = df[df.Year == 2019]
    scatter_grid(test)
    scatter_grid(test, luxury=True)
    residual_grid(df)
