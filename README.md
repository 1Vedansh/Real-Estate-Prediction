# Cook County residential sale-price prediction

A local web application estimates historical residential sale prices in Cook County, Illinois. The fitted XGBoost model used 409,740 eligible sales from 2013–2018. On 68,257 held-out sales from 2019, its mean absolute error was $68,505. Estimates describe the historical market covered by the data. [Technical report](report/Cook-County-Valuation.pdf)

Touch me for the [Processed Datasets](https://drive.google.com/drive/folders/1RlzhTTZAu9tfSTTsNSdvLkGUquIE6puI?usp=sharing).

## Run the estimator

Download or clone the project, open the directory containing this README, and use **64-bit Python 3.12**. The following commands create an isolated environment, install dependencies and start the application.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code/valuation_application/requirements.txt
.\.venv\Scripts\python.exe code/valuation_application/valuation_app.py
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r code/valuation_application/requirements.txt
.venv/bin/python code/valuation_application/valuation_app.py
```

The server loads the bundled model and opens a browser on a local address. If the browser does not open automatically, use the URL printed in the terminal. Press Ctrl+C in the terminal to stop the server. On Windows, the included launcher also works when the configured environment is active.

## Try a prediction

1. Open Sale 01. Its estimate is **$475,845** and its recorded sale price is **$588,000**. The historical range contains the sale.
2. Move the building-area slider and choose **Estimate price**. The comparison shows the difference from the original property's estimate. The adjacent number field accepts an exact area. Reset restores the original record.
3. Enter **1500000** as the observed price for the restored Sale 01 and estimate again. This flags the observed price for review. The observed price is used only for comparison.
4. Select **Custom property** to enter location and date. Blank physical attributes use the fitted missing-value handling. A recorded example keeps its other recorded attributes, including coordinates, when a displayed field is edited.
5. Open **How to read the range** for 2019 coverage. The theme button remembers the last choice in that browser. The skyline has a pause button and honors the device's reduced-motion setting.

## Folder guide

| Folder | Contents |
|---|---|
| data | All CSVs, compressed predictions, experiment settings and logs |
| code | Python inference server, dependencies and training source |
| ui | HTML, styles and browser scripts |
| model | Fitted estimator, calibration, example inputs and Windows runtime |
| report | Technical report, LaTeX source and figures |
| course | Project brief and grading rubric |

## Implementation

Python handles data preparation, training, model selection, calibration, evaluation and inference. The browser uses HTML, CSS and JavaScript for inputs, animation and result presentation. The fitted pipeline and Python prediction routine are shared across all property scenarios. [Inference code](code/valuation_application/valuation.py) · [Python server](code/valuation_application/valuation_app.py) · [Training code](code/model_training/)


## Reproduce model selection and retrain from raw sales

From the project root, activate the Python environment used above (or substitute its Python executable in these commands). The first command previews the jobs. The second executes them on the CPU, starting from `data/export.csv`.

```sh
python code/model_training/retrain.py --list
python code/model_training/retrain.py --output retraining-run
```

The runner creates a new directory, snapshots the Python training scripts, and runs each job in a separate process. The complete run includes both PCA representations, full-cohort feature-removal experiments and final verification. Allow more time than the final estimator fit alone. Each completed job saves its outputs. Elapsed times and exit codes are in `retraining-run/job_times.csv`.

| Step | What the pipeline does | Evidence inside the run |
|---|---|---|
| Prepare | Audit the raw sales, apply eligibility rules, and create chronological splits. The main analysis excludes $1 transactions. | `stage1.md`, `stage2/sales.csv.gz` |
| Compare | Train baselines and five tree families on 2013–2017. Compare original and PCA features for each tree family and rank benchmark candidates by overall **2018 dollar MAE**. | `selection.csv` (best first), `stage4/metrics.csv`, `stage4/learning_curves.csv` |
| Calibrate and study features | Reuse out-of-sample 2018 predictions for the error band. Refit seven model families with location or size removed. | `final/calibration.json`, `final/full_ablation.csv` |
| Refit and evaluate | Clone the selected benchmark estimator and refit preprocessing and trees on 2013–2018. Score the result on held-out 2019 sales and verify saved predictions and calibration. | `final/winner.joblib`, `final/held_out_metrics.csv`, `final/examples.json` |

In the published comparison, XGBoost on original features won with a 2018 MAE of $69,104, followed by Random Forest on original features at $69,696. A fresh run computes the ranking again. The finalization scripts reproduce this particular experiment and check its cohort counts and winning configuration. If the overall winner changes, the run stops before finalization and retains the new leaderboard for inspection.

To use the rebuilt estimator with its matching calibration and examples, run:

```sh
python code/valuation_application/valuation_app.py --model-dir retraining-run/final
```

Launching the app without this option loads the published model. [Pipeline runner](code/model_training/retrain.py) · [Benchmark and selection code](code/model_benchmarking/benchmark_trees.py) · [Calibration and refit code](code/model_training/finish_project.py)

## Report and supporting evidence

The [nine-page report](report/Cook-County-Valuation.pdf) is the complete written submission. It includes the validation and held-out benchmark tables, leakage audit, three analyses, uncertainty assessment and worked UI example. Editable LaTeX and figures are in the report directory.

To regenerate the additional report analyses after a completed training run, use the same Python environment and run these commands from the project root:

```sh
python code/data_preparation/cohort_eda.py --prepared retraining-run/stage2/sales.csv.gz
python code/evaluation_reporting/crossmodel.py retraining-run all
python code/evaluation_reporting/crossmodel_plots.py
python code/evaluation_reporting/report_evidence.py
```

The cross-model run produces separate cached predictions for each family and joins them by evaluation deed; its verification table compares reproduced and archived MAEs. To split the work, use the script's `prepare`, individual `fit --model`, and `summarize` jobs. The calibration comparison uses the bundled out-of-sample forecasts; its exploratory alternative does not modify the app model. The figure scripts write tables to `data/` and figures to `report/`.

To rebuild the report, run this command inside `report/` with a LaTeX installation:

```sh
pdflatex -jobname=Cook-County-Valuation report.tex
```

The raw export is about 268 MB. The measured sizes of the raw CSV plus the retained benchmark, refit and matrix-cache files total about 397 MiB before optional cross-model caches, additional copies or the Python environment. Allow additional disk space and RAM for dense matrices, especially during PCA. End-to-end runtime and peak RAM depend on the machine. The original refit alone took 37.9 seconds; this excludes the earlier experiments. If a download omits the original CSV, retrieve the [archived county dataset](https://datacatalog.cookcountyil.gov/d/5pge-nu6u), preserve the original export format and verify its SHA-256 against `6d5ba99a73f9eb410a1d9a819e5cd5ec852dc497ede3c8cb269f42d30fad5eca` before reproducing the study.

## Code responsibilities

The five folders group the work by responsibility.

| Folder | Responsibility |
|---|---|
| `code/data_preparation/` | Source audit, cleaning, feature preparation and exploratory analysis |
| `code/model_benchmarking/` | Linear baselines, tree comparisons and PCA experiments |
| `code/model_training/` | Pipeline orchestration, final refitting, ablation and training-period checks |
| `code/evaluation_reporting/` | Held-out evaluation, verification, cross-model diagnostics and report figures |
| `code/valuation_application/` | Saved-model inference, local web server and Python dependency list |

The retraining runner copies its component scripts into a new run directory before executing them. Use that entry point to reproduce training from these organized sources.
