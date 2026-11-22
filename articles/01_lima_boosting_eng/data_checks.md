# Data Checks (Article 1)

Date: November 15, 2026. The source checks compare the article's numbers with frozen local
artifacts under `data/h3/res8/stshn/`, obtained from completed Nebius runs, and `results/stshn_v2/`.
This is an English translation of the source check log, not a new experimental audit.

Localization check: the current v2 metric files no longer reproduce the saved Russian
F13 chart. The English F13 therefore translates labels directly in that original SVG,
preserving its plotted geometry and original numbers. Its manifest entry identifies
the source SVG rather than claiming regeneration from the current metric files.
The source-data hashes for the other twelve static figures match the original manifest.

## Grid and Period

- **2,120 cells:** cells.parquet and axis 1 of X_counts.npy. The plans used a preliminary estimate of 2,211 before filtering for cells with buildings or roads. The article uses the actual 2,120.
- **302 days:** days.parquet, January 1–October 29, 2026. Warm-up indices 0–29; training 30–211 (January 31–July 31); gap 212–218; validation 219–257 (August 8–September 15); gap 258–264; test 265–301 (September 23–October 29). This agrees with report_tensor.json and the test range in report_stshn.md.
- **511 hidden cells:** 20% of resolution-6 parents (82 parents), seed 0. Reproduced through dataset.py's hidden_cells(); matches metrics_baselines_day.json, spatial_holdout.hidden_cells = 511.

## Incidents and Channels

- Tensor sum: **71,715**, matching report_tensor.json. Channel counts: hurto 29,526; robo 11,115; vehiculo 6,236; estafa_extorsion 12,445; otros 12,393. These match events_by_channel.
- Excluded violencia_familiar: 44,831; outside the grid: 504; before exclusions: 117,050. Check: 117,050 − 44,831 − 504 = 71,715.
- Zero cell-day pairs: 91.47%, computed from the tensor. The test any-channel positive rate is 8.36% in report_tensor.json, consistent with the article.
- Cells with at least one incident: 1,234; cells with no incidents: 886, matching cells_never_any_event.
- Top 5% of cells: 106, using round(0.05 × 2,120) and evaluate.py's top_idx rule. They capture 40.6% of incidents over the period; Gini = 0.80. The first script version sorted the Gini calculation in the wrong direction and returned zero; it was corrected and F04 regenerated.

## Metrics and Bootstrap Checks

- EWM-30: PAI@5% 8.248 [7.998, 8.501], hit@5% 0.4124, PR-AUC 0.494, Brier 0.0545, ECE 0.0038, top5%_stability 0.9447. All values come from metrics_baselines_day.json.
- Recomputed adjacent-day top-5% Jaccard from pred_test_ewm_30.npy: 0.945, matching top5%_stability. The first version used bitwise `&` on arrays and returned 1.0; this was replaced with set operations and F05 regenerated.
- Paired differences against EWM-30 in F12, computed in make_figures.py using evaluate.py's paired_pai_diff logic, seed 0, 10,000 resamples: fixed_map −0.255 [−0.375, −0.137]; ewm_7 −0.229 [−0.348, −0.113]; upd_map −0.229 [−0.333, −0.123]; hist_rate −0.824 [−1.031, −0.607]; gbm −0.732 [−0.899, −0.555]. These are symmetric with metrics_baselines_day.json's EWM-30 vs. fixed_map difference of +0.255 [+0.137, +0.375].
- Historical audit note: ST-SHN rows were extracted from report_stshn.md using regular expressions and averaged across seeds. The aggregation discrepancy is documented in results/stshn_v2/evaluation_audit.md: for A0, PAI(mean prediction) = 8.2241 versus mean PAI = 8.1797. The current F12 generator contains the simple baselines and legacy GBM only.
- a0_paper is a sketch, not a faithful port. a0_authors has no metrics in the final report. This is a historical source-log note; these models are not discussed in the current article.

## Preregistered Day-Selection Rules

- F01: the test day with the median incident count is October 27, 2026, index 34 of 37, with 237 incidents. The rule was fixed before inspecting predictions; the day is Tuesday (dow = 1).
- F14: maximum/minimum daily EWM-30 PAI@5% select October 28, 2026 (10.39), and October 2, 2026 (6.45).

## v2 Neural Models (Section 10 Preview)

The r-family was run on the VM with seeds 0–2. One graph-model seed was interrupted,
leaving only `_latest.pt`; it is excluded from the preview. Values come from
`results/stshn_v2/experiments/v2_r*/seed_*/metrics.json`:

- Best residual variant: 8.21–8.22; paired Δ relative to EWM-30 of −0.028 to −0.042; the CI includes zero.
- Temporal-convolution variant: 8.19–8.21; Δ of −0.044 to −0.061; the CI includes zero.
- Unstructured MLP: 8.04–8.13; some CIs lie below zero.
- Identity check, using only the prior: 8.238; Δ −0.012 [−0.083, 0.055]. This reproduces the baseline to the stated precision: 8.248 in metrics_baselines_day.json and 8.238 for the v2 EWM replica.

Architecture names are deliberately not disclosed in Article 1, which previews Article 2.

## v2 Status

`v2_b1_lightgbm_temporal`, `v2_b2_lightgbm_spatial` and `v2_b3_lightgbm_residual` are
**trained and evaluated**. The November 15, 2026 Nebius VM run used H3_RES=8 and seeds
0/1/2 and took 18 seconds in total. Artifacts under `results/stshn_v2/experiments/<id>/seed_<s>/`
were retrieved with `--pull-results`. F13 is based on these frozen artifacts.

- b1: PAI@5% 5.835 / 5.604 / 5.728; paired Δ relative to EWM-30 of −2.41 [−2.67, −2.17], etc.
- b2: 5.508 / 5.386 / 5.363, worse than b1; urban features did not help.
- b3: 4.979 / **0.007** / 5.868, unstable; Brier 0.47–0.82 vs. 0.055 for EWM-30. Naive residual learning damages prior calibration. The degenerate seed is shown in F13, not excluded.
- All nine paired CIs lie entirely below zero, matching preregistered scenario C: EWM-30 is significantly better.
- F09 is pending: no saved LightGBM boosters, only feature_importance.json. SHAP requires retraining and saving the boosters.
- F10 is deferred: b3 instability would make the b3−EWM difference map misleading; b2−b1 may be considered later.
- Evaluation audit P0.1 is complete: differences between means and paired differences are explained by nonlinear aggregation and calibration.

## Interpretation Limits

- An incident is a recorded report with coordinates. Approximately 30% of reports lack coordinates; this varies by district. Fraud/extortion coordinates may be the complainant's address, hence the separate channel.
- Approximately 68% of eventual reports are filed within 24 hours, an input-delay estimate from project_description.
- The OSM snapshot dated November 11, 2026 postdates test. The source log requires a suitable historical snapshot for v2 but does not confirm its use. The current article explicitly states this limitation. Urban features describe the environment and do not establish causes.
- Seven-day gaps separate target-date periods but do not eliminate overlap in 28- and 90-day historical windows. Historical incident features use days before the target day.
- EWM's historical update is not trained; isotonic probability calibration is fitted on validation data.
