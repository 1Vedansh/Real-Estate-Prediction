"""Assemble the rubric review from saved results without retraining."""
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"final"


def main():
    benchmark=pd.read_csv(ROOT/"stage4/metrics.csv")
    leaders=benchmark.query("Split=='Validation' and Segment=='All'").sort_values("MAE_USD")
    assert (leaders.iloc[0].Model,leaders.iloc[0].Features)==("XGBoost","Original")
    study=pd.read_csv(OUT/"full_ablation.csv")
    assert len(study)==21 and study.Model.nunique()==7
    metrics=pd.read_csv(OUT/"held_out_metrics.csv")
    total=metrics.query("field=='Overall'").iloc[0]
    tails=metrics.query("field=='Price segment'").set_index("group")
    impute=pd.read_csv(OUT/"eligible_imputation.csv")
    periods=pd.read_csv(OUT/"benchmark_periods.csv").set_index("period")
    base=benchmark.query("Split=='Test' and Segment=='All' and Model=='XGBoost' and Features=='Original'").iloc[0]
    jobs=[]
    for path in sorted((OUT/"jobs").glob("*.json")):
        row=json.loads(path.read_text())
        jobs.append({"job":path.stem,"elapsed_seconds":row["job_seconds"],"estimator_fit_seconds":row.get("fit_seconds")})
    times=pd.DataFrame(jobs).sort_values("elapsed_seconds",ascending=False)
    times.to_csv(OUT/"runtimes.csv",index=False)
    refit=times[times.job=="refit"].iloc[0]
    verified=json.loads((OUT/"jobs/verify.json").read_text())
    assert verified["held_out_replayed"]==total.Sales==68257
    lines=[
        "# Cook County residential valuation · final project",
        "",f"The final model estimated 2019 sale prices with a mean absolute error of **${total.MAE_USD:,.0f}**. "
        f"Half of its percentage errors were below {total.Median_APE_pct:.1f}%. Its RMSE was ${total.RMSE_USD:,.0f}, "
        f"R² was {total.R2:.3f}, and natural-log RMSE was {total.Log_RMSE:.3f}.",
        "", "## Data and prediction setting",
        "", "Estimate nominal USD market sale price at the valuation date in known Cook County neighbourhoods. "
        "Use the archived sales table because the county already linked each transaction to assessor characteristics from its sale year. "
        "This gives a transaction-level target, 51 candidate inputs, and enough historical records for three ordered periods. "
        "A separately available assessor characteristics table has building-level rows and can multiply sales on multi-building parcels. "
        "The existing historical join avoids that extra join and its ambiguity. A same-year record can still contain an update recorded after the sale. "
        "[Archived sales](https://catalog.data.gov/dataset/assessor-archived-05-11-2022-residential-sales-data) · "
        "[County release notes](https://datacatalog.cookcountyil.gov/stories/s/Cook-County-Assessor-Valuation-Data-Release/p2kt-hk36/) · "
        "[Additional characteristics source](https://datacatalog.cookcountyil.gov/d/x54s-btds) · "
        "[County terms and accuracy limitations](https://www.cookcountyil.gov/terms-use)",
        "", "Stage 1 counted 583,370 rows and 83 fields. Stage 2 retained 574,788 single-property positive-price sales. "
        "Excluding nominal $1 transfers leaves 477,997 sales: 337,093 in 2013–2017, 72,647 in 2018 and 68,257 in 2019. "
        "All eligible rows in each period were used. Other low-price sales may still be non-market transactions. "
        "Rooms and bedrooms correlated at 0.90 in training. Ridge shrinks unstable linear coefficients, tree splits can substitute correlated predictors, "
        "and PCA combines their variation. Interpret individual feature contributions accordingly.",
        "", "### Leakage and input audit", "",
        "| Group | Treatment and reason |","|---|---|",
        "| Price, assessments and transaction-selection flags | Sale Price is the label. Exclude assessor estimates, Most Recent Sale, Pure Market Filter and sale-derived price ratios. |",
        "| Identifiers and repeat sales | Keep deed and PIN for grouping. Remove ambiguous transactions. Repeated sales on different dates may occur across periods. The model receives neither ID nor the parcel’s prior price. |",
        "| Property, location and risk attributes | Use sale-year physical characteristics, location codes, coordinates and county risk indicators. Missingness varies by property class. Historical update dates within a year are uncertain. Omit sparse renovation and empty large-lot fields. |",
        "| Calendar | Derive month and year from the valuation date. Prices remain nominal. Calendar features capture observed market movement; trees extrapolate poorly beyond their training years. |",
        "| Historical price baseline | Calculate neighbourhood medians using earlier training sales and use the training global median for an unseen group. |",
        "| Learned preprocessing | Fit medians, missingness handling, encoding, scaling, PCA when applicable, quantile bins and price bounds on each fit period only. |",
        "",f"Repeating Stage 2’s controlled imputation comparison after the $1 exclusion gave 2018 MAEs of "
        f"${impute.iloc[0].MAE_USD:,.0f} for global medians and ${impute.iloc[1].MAE_USD:,.0f} for class-and-township medians. "
        "The original global-median choice holds. See [missingness profiles](../stage2/missingness_by_group.csv), "
        "[training distributions](../stage2/training_data.png) and [feature relationships](../stage3/training_features.png).",
        "", "## Benchmark, refit and calibration",
        "", "Stage 3 selected log-price by validation MAE. Stage 4 compared the global and neighbourhood medians, core OLS, Ridge and five tree models. "
        "For each tree family it compared original inputs with training-fitted PCA. Thirty-two components retained 93.4% of variance. "
        "Each tree family’s validation MAE increased with PCA. The supplementary matched Ridge comparison also increased validation MAE "
        "with PCA. It uses the tree benchmark’s capped category encoding; the Stage 3 Ridge baseline uses the original uncapped encoding. "
        "Core OLS serves as the small-feature reference and the median rules summarize observed historical prices. "
        "See the [benchmark table](../stage4/report.md), [metrics](../stage4/metrics.csv), [learning curves](../stage4/diagnostics.png) "
        "and [Ridge PCA comparison](ridge_pca.csv).",
        "", "Lock XGBoost without PCA, 160 rounds, depth 7, learning rate 0.09, row sampling 0.80, column sampling 0.85, "
        "histogram trees, four CPU workers and seed 42. Retain the category cap of 12 and up to 64 training quantile bins. "
        "The 2018 MAE was $69,104. Refit preprocessing and trees from scratch on all 409,740 eligible 2013–2018 sales. "
        "Evaluate once for this release on the 2019 **held-out test set**, which Stage 4 had already reported. "
        f"Compared with the earlier XGBoost fit, the refit reduced held-out MAE from ${base.MAE_USD:,.0f} by "
        f"${base.MAE_USD-total.MAE_USD:,.0f}. Only the locked winner received the extra year of fitting data. "
        "[Settings](settings.json) · [held-out metrics](held_out_metrics.csv)",
        "",f"For the same frozen Stage 4 winner, MAE was ${periods.loc['train','MAE_USD']:,.0f} on its fitting period, "
        f"${periods.loc['validation','MAE_USD']:,.0f} in 2018, and ${periods.loc['test','MAE_USD']:,.0f} in 2019. "
        f"The observed median price moved from ${periods.loc['train','price_median']:,.0f} to ${periods.loc['test','price_median']:,.0f} "
        "between the training and test cohorts. Differences can reflect changes in both prices and the mix of homes sold. "
        "[Same-model period comparison](benchmark_periods.csv)",
        "", "The 95th percentile of absolute log-price error on out-of-sample 2018 predictions from the 2013–2017 winner sets the multiplicative band. "
        "2018 also informed model selection. This is an empirical transferred range, with coverage sensitive to market and input changes. "
        f"The band covered {total.coverage:.1%} of 2019 sales and flagged {total.flagged:,}. "
        f"Coverage in the inexpensive segment was only {tails.loc['Low','coverage']:.1%}. Flags warrant review, particularly for sparse inputs. "
        "[Calibration records](calibration_sales.csv.gz) · [held-out estimates and flags](held_out_predictions.csv.gz)",
        "", "## Three graded analyses", "",
        "1. **Feature removal.** Each contrast uses the same full training and validation cohorts, model settings and preprocessing as its original-feature benchmark. "
        "Subtract each model’s reported all-feature MAE from the new reduced-feature MAE. Tree transforms operate per input column, so dropping their encoded columns "
        "and corresponding missing indicators preserves the fitted transforms for retained inputs. Core OLS removes the intersecting core inputs. "
        "The median rules are reported as references. The archive contains no historical comparable-sales aggregate among the fitted model features.",
        "", "| Model | All features MAE | Change removing location | Change removing size and rooms |","|---|---:|---:|---:|"]
    for name,g in study.groupby("Model"):
        g=g.set_index("Features")
        lines.append(f"| {name} | ${g.loc['All features','MAE_USD']:,.0f} | ${g.loc['Without location','Change_USD']:+,.0f} | ${g.loc['Without size','Change_USD']:+,.0f} |")
    x=study[study.Model=="XGBoost"].set_index("Features")
    lines += ["", f"For XGBoost, the location group accounts for a ${x.loc['Without location','Change_USD']:,.0f} rise in validation MAE when removed. "
              "This measures predictive contribution conditional on the other inputs. The experiment does not identify a causal effect on sale prices.",
              "", "2. **Prediction visualization.** The feature-removal plot compares predicted and observed medians across 2018 price deciles for seven models. "
              "The final-model figure shows actual versus predicted prices, a geographic error map, monthly price trends and segment MAE. "
              "The diagonal in the price plot is exact agreement. The map requires at least five sales per plotted cell. "
              "[Model comparisons](full_ablation.png) · [Final model on held-out sales](held_out_evaluation.png)",
              "", "3. **Error analysis.** The benchmark compares low- and high-price errors for every model. Final-model diagnostics also group errors by quarter, "
              f"township and property class. Among the {int(tails.loc['High','Sales']):,} sales at or above $532,500, the refit underestimated price by "
              f"${abs(tails.loc['High','Mean_signed_error_USD']):,.0f} on average. Among sales at or below $48,000, it overestimated by "
              f"${tails.loc['Low','Mean_signed_error_USD']:,.0f}. These training-defined bands capture high- and low-price properties. "
              "Legal distress status is unavailable. An extreme gap can reflect an unusual transaction, an unobserved improvement, or a stale attribute.",
              "", "## Runtime and reproduction", "",
              f"The refit took {refit.elapsed_seconds:.1f} seconds, including {refit.estimator_fit_seconds:.1f} seconds inside XGBoost fit. "
              f"The longest measured new job was {times.iloc[0].job} at {times.iloc[0].elapsed_seconds:.1f} seconds. Timings are local elapsed seconds "
              "inside each Python job and exclude interpreter startup. Historical benchmark timings were not captured. "
              "[New job runtimes](runtimes.csv) · [Local commands](../RUN_PROJECT.md)",
              "", "## Rubric and submission", "",
              "| Component | Marks | Evidence or remaining action |","|---|---:|---|",
              "| Exploration and preprocessing | 2 | Stages 1–2, eligibility audit, eligible imputation comparison, missingness by class, place and year |",
              "| Benchmarking | 5 | Baselines, five tree models, PCA variance and paired comparisons, metrics and settings |",
              "| Additional analyses | 6 | Full-cohort ablation, prediction visualization and error analysis above |",
              "| Functional UI | 2 | Run python valuation_app.py. Smoke test replayed 12 records, exercised new-property entry, invalid input and review flags. |",
              "| Individual viva | 5 | Each member explains the whole pipeline and their own contribution during the viva. |",
              "", "The remaining team tasks are to add the five names and accurate contribution credits, assemble the presentation in the course’s requested format, "
              "rehearse the live demo, submit the required materials through the course channel and attend the presentation and individual viva. "
              "No deadline or submission portal is specified in the supplied PDFs.",
              "", "Suggested presentation sequence: problem and source; cleaning and chronological splits; baselines, PCA and ensembles; ablation and held-out errors; "
              "live valuation and limitations. Every member should be ready to trace one sale and explain the $1 rule, why 2018 can calibrate the earlier fit, "
              "why the final app was refitted, the meaning of MAE versus RMSE, and why low-price interval coverage is weak. "
              "For the demo, open a recorded example, inspect its observed gap, change one property characteristic and explain how the estimate moves."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
