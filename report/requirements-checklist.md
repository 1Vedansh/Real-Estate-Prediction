# Requirement-to-evidence checklist

Page numbers refer to the single [submission report](Cook-County-Valuation.pdf). Detailed tables and editable source remain in the project.

| Requirement | Status at initial audit | Verified evidence in this submission |
|---|---|---|
| Historical sale-price task and target | Satisfied | Report pp. 1–4. Countywide historical market, nominal dollars, price versus log-price comparison. |
| 100,000 eligible records and 50+ inputs | Implemented, inadequately documented | Report p. 2. 477,997 eligible sales. All 51 named inputs varied in benchmark training data: 49 assessor fields and two calendar features before encoding. |
| Provenance, alignment, leakage and repeat properties | Partially reported; repeat counts and field-level definitions missing | Report p. 2. Official archive and metadata URLs, file fingerprint, publisher’s sale-year alignment, input decisions and timing limits. |
| Cleaning, exploratory analysis and imputation | Cleaning and imputation completed; principal EDA figure used an earlier cohort | Report pp. 2–3. Regenerated price, year, geographic, class and missingness evidence after excluding $1 sales. Quantified other nominal prices and repeat parcels; computed correlations and VIFs. |
| PCA, Decision Tree, Random Forest, all course boosting types and baselines | Satisfied; course mapping and complete metric presentation missing | Report p. 4. Matched chronological splits, five metrics, original/PCA comparisons, PCA probe and checks against lecture and tutorial content. |
| A. Full-cohort feature removal | Satisfied | Report p. 5. Verified all 21 MAEs for seven learned families against the original benchmark or corresponding removal jobs, and checked each change. Median baseline exceptions explained. |
| B. Comparable data and prediction visualizations | Cross-model prediction and residual panels missing | Report pp. 3, 6–7. Nine original-representation methods replayed on the same deeds, common axes, full price range and million-dollar detail. PCA variants compared separately in benchmark tables. |
| E. Systematic error analysis | Price segments available; matched geography, class and year comparisons missing | Report pp. 6–8. All nine methods, both evaluation years, each observed township and property class, price segments and signed errors. Full results in data/crossmodel_groups.csv. Distress status is unavailable. |
| Historical uncertainty and responsible use | Published calibration completed; width and temporal sensitivity missing | Report pp. 7–9. Documented reuse of 2018, transfer to final refit, median widths and coverage trade-offs. The alternative is an exploratory retrospective check. |
| Functional UI and reproducibility | Implemented; screenshot and observed-price independence inadequately demonstrated | Report p. 9and README. Actual browser capture and successful checks on all 12 saved sales. Changing the comparison price from blank to $588,000 to $1,500,000 preserved the same estimate and limits. |
| Presentation and individual viva | Live assessment | The report, worked example, software and evidence support these activities. Presentation delivery and individual viva assessment are outside the written submission. |

## Administrative discrepancy

The general marking scheme specifies four students. The topic brief permits four to five. The cover lists the five actual members and roll numbers supplied by the team. The team reports that five members are permitted; the two supplied documents retain different wording.

## Remaining evidence limits

- The original download date, a numbered dataset release and an explicit dataset-specific license were not documented. The project README and source audit provide the archive identifier, publisher metadata, exact local file hash and county terms.
- The archive lacks within-year revision timestamps for mutable assessor fields and independently verified transaction distress labels. Test results apply to the stated historical use case.
- The team had already seen benchmark results for 2019. Neither a newly untouched evaluation year nor independent confirmation of future interval coverage is available in this extract.
