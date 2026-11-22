# Geospatial Risk: What Urban Features Add to Incident History

*Can we improve crime incident forecasts by supplementing incident history with characteristics
of the urban environment? Using open data from Lima, we produce daily risk estimates for
2,120 H3 cells. Inspired by Risk Terrain Modeling (RTM), we encode points of interest (POIs),
buildings and the street network as potential spatial risk factors. We compare gradient
boosting with historical baselines by measuring the share of next-day incidents captured
by the 5% of cells with the highest predicted risk.*

The study relies entirely on **open data**. Peru's Ministry of the Interior publishes
records of reported crime incidents in Lima through SIDPOL as a public ArcGIS layer.
Urban features come from OpenStreetMap. The data are available for independent
reproduction of the analysis, from source records to risk maps.

## 1. Tomorrow's Map Is Still Empty

Three maps of the same area: on the left, recorded incidents over the 28 days before
October 27, 2026; in the center, the EWM-30 model's forecast for the next day;
on the right, the observed distribution of incidents.

![F01](figures/fig_F01_hero.png)

We estimate risk at the cell level rather than predict exact incident coordinates.
Throughout this article, an incident means a police-recorded event with a known location.
The data reflect criminal activity, reporting behavior and recording practices.
The illustration uses the test day with the median incident count; this selection rule
was fixed before inspecting the forecasts.

## 2. The Prediction Task: Hexagons and Five Channels

The grid contains 2,120 H3 resolution-8 cells, approximately 0.87 km² each. This is the
model's coverage area, not the administrative boundary of Lima. Forecasts are produced
daily: inputs are incident counts for D−28 through D−1, and the output is the probability
of a recorded incident in each cell on day D.

![F02](figures/fig_F02_grid.png)

There are five channels, grouped by crime type:

![F03](figures/fig_F03_channels.png)

Theft (`hurto`) accounts for 41% of the 71,715 incidents in the panel, followed by robbery,
vehicle theft, fraud and extortion, and other offenses. Fraud and extortion form a separate
channel: they often occur by phone or online, and the coordinate may represent the
complainant's address. Domestic violence (44,831 reports) is excluded by the task definition
as a separate process with a different geography. The source dataset contains 117,050
cleaned SIDPOL records for 2026; the excluded reports and 504 incidents outside the grid
are removed from this total.

Approximately 30% of reports have no coordinates, with the share varying by district.
Some records share coordinates at police stations. We do not apply corrective weights:
all measures refer to recorded incidents with known coordinates. Urban features are
derived from an OSM snapshot dated November 11, 2026.

## 3. Why Yesterday's Hotspots Are Not Tomorrow's

There are no incidents in 91.5% of cell-day pairs. During the year, incidents were recorded
in only 1,234 of the 2,120 cells. Incidents are highly concentrated in space: the top 5%
of cells (106 cells) account for 41% of annual incidents, with a Gini coefficient of 0.80.
This motivates evaluating models by incident capture within 5% of the territory.

![F04](figures/fig_F04_sparsity.png)

However, the cells with the highest incident counts change from day to day. The Jaccard
index between adjacent days' top-5% sets is 0.24 for observed data and 0.94 for the smoothed
EWM-30 forecast. Persistent spatial concentration coexists with high day-to-day variability,
which is what the models attempt to predict. Daily incident volume is relatively stable
at approximately 238 incidents. We do not model seasonality over the 302-day period;
weekly patterns, holidays and paydays are represented by calendar features.
Only approximately 68% of reports eventually recorded are filed within 24 hours of the
incident. This delay limits the availability of day D−1 data for operational forecasting.

![F05](figures/fig_F05_persistence.png)

The animation shows the daily incident distribution on the left and the model's rolling
28-day window on the right. Fixed color scales allow comparison across frames.

![F16: animated incident history](figures/fig_F16_history_anim.gif)

## 4. Experimental Design

The study covers 302 days in 2026. The first 30 days are used to build historical features.
The remaining data are divided into three consecutive periods:

- **Training set:** January 31 through July 31, 182 days.
- **Validation set:** August 8 through September 15, 39 days.
- **Test set:** September 23 through October 29, 37 days.

Seven-day gaps separate the target-date periods. These gaps separate the splits in time
but do not eliminate overlap between 28- and 90-day historical windows. Forecasts for day D
use only incidents from days before D; this history may include observations from the
previous split. The validation set is used for hyperparameter selection. The test set is
fixed and reserved for final evaluation. All models are evaluated with the same code,
top-k values, deterministic tie-breaking rule and set of metrics.

![F06](figures/fig_F06_timeline.png)

```mermaid
flowchart LR
    A[Incident history] --> B[H3 res 8 + date + category]
    B --> C[Historical features: data before day D]
    O[OSM snapshot: date limitation] --> C
    C --> T[Training set] --> V[Validation set: hyperparameter selection]
    V --> F[Freeze model] --> X[Test set: final evaluation] --> R[Tables + maps + CIs]
```

## 5. Simple Baselines for Comparison

The historical baselines do not require fitting a predictive model: a fixed map, an
updated map, a day-of-week baseline, and EWM with half-lives of 7 and 30 days. Their scores
are converted into probabilities by a calibration model fitted on the validation set.
We also evaluate the original version of LightGBM, referred to below as legacy LightGBM,
trained on daily features.

![F07](figures/fig_F07_baselines.png)

**EWM-30** (exponentially weighted mean, 30-day half-life) is a historical score that does
not require fitting a predictive model. For each cell, it computes a weighted sum of daily
incidents, with incidents N days ago assigned a weight of 0.977ᴺ. An observation's weight
halves every 30 days, so recent incidents have a stronger influence. The score is converted
into a probability through isotonic calibration fitted on the validation set.
The historical update itself follows a formula and does not require training; this does
not mean that the complete probability-estimation pipeline contains no fitted component.

The best simple baseline is **EWM-30: PAI@5% = 8.25** [8.00–8.50], hit@5% = 41.2%.
The fixed map scores 7.99, the day-of-week baseline 7.42, and legacy LightGBM 7.52.
The half-life determines how quickly EWM adapts: 7 days increases sensitivity to noise
(8.02), while the fixed map does not account for changes over time. A 30-day half-life
captures gradual drift (+0.26 [0.14, 0.37] relative to the fixed map; the CI excludes zero).

This result does not yet establish the limits of boosting: legacy LightGBM did not use
calendar or urban features, or a residual formulation. These additions are tested in
the v2 experiments.

## 6. Features for LightGBM

We use three feature families:

- **Temporal:** 1/7/28/90-day lags with availability masks, rolling aggregates and EWM-7/30.
- **Calendar:** day of the week, holidays and paydays.
- **Urban:** POIs, building morphology and the street network.

Availability masks distinguish missing history from an absence of incidents. If a cell's
90-day lag is unavailable, it must not be interpreted as zero activity. History availability
is encoded by separate flags and the number of days since the first and most recent
incident. All aggregates use only days before D.

![F08](figures/fig_F08_atlas.png)

The OSM snapshot date is a separate limitation of the experiment. The available snapshot,
dated November 11, 2026, postdates the test period, which ended on October 29, 2026.
The v2 code loads precomputed urban features without checking their source date;
the experiment materials do not confirm that a historical snapshot available before the
forecast dates was used. Results for models with urban features therefore cannot be
considered fully checked for temporal leakage from OSM. Such a check requires rebuilding
the features from a historical snapshot and repeating the evaluation.
Buildings and roads describe the environment but are not established causes of criminal
activity. OSM completeness is uneven: a cell with no mapped objects may contain a park,
a market or an insufficiently mapped area.

## 7. Three Hypotheses

```mermaid
flowchart TB
    CR[Incident history before D] --> TIME[Lags + rolling aggregates + EWM]
    CAL[Calendar for D] --> TIME
    OSM[POIs + buildings + roads] --> SPACE[Urban features]
    MASK[Availability masks] --> B1
    TIME --> B1[LightGBM b1: temporal model]
    TIME --> B2[LightGBM b2: model with urban features]
    SPACE --> B2
    MASK --> B2
    TIME --> B3[LightGBM b3: correction to the EWM-30 logit]
    SPACE --> B3
    BASE[EWM-30: baseline estimate] --> B3
    B1 --> P1[Cell-level risk]
    B2 --> P1
    B3 --> P1
    P1 --> TOP[Top 1/5/10% of territory]
```

- **b1, temporal model:** can incident history and calendar features outperform EWM-30?
- **b2, model with urban features:** do POIs, buildings and roads improve on **b1**?
- **b3, model with an EWM-30 correction:** can boosting improve the **logit** of the
  EWM-30 baseline estimate, hereafter the prior, while retaining its predictive quality?

The third model learns a correction to the EWM-30 logit:

$\operatorname{logit}(p_{final})=\operatorname{logit}(\mathrm{clip}(p_{EWM})) + f_{LightGBM}(x)$.

This is a base-margin formulation, not regression on residuals. A zero correction should
reproduce EWM-30. For 511 cells with hidden history, p_EWM cannot be recomputed from
unavailable past observations.

## 8. What Does PAI@5% = 8.25 Mean?

The model ranks 2,120 cells. The metric hit@5% is the share of a day's incidents captured
by the top 5% (106 cells), accounting for the incident count in each cell.
PAI@5% = hit@5% / 0.05 = 8.25. This is a **concentration ratio**, not a claim that
"probability increases eightfold": PAI = 1 under a uniform distribution.

![F11](figures/fig_F11_capture.png)

Ranking quality and probability accuracy are evaluated separately. EWM-30 achieves a
Brier score of 0.055, ECE of 0.4%, ROC-AUC of 0.92 and PR-AUC of 0.49, compared with a
random baseline of 0.084 at a positive rate of 8.4%. Isotonic calibration is fitted on the
validation set. Comparisons are **paired over the same days**; uncertainty is estimated
using a day-block bootstrap with 10,000 resamples and 95% CIs:

![F12](figures/fig_F12_forest.png)

EWM-30 significantly outperforms the other simple baselines and legacy LightGBM.
The figure defines the difference as the comparison model's PAI@5% minus EWM-30's PAI@5%:
all 95% CIs lie entirely below zero, indicating an advantage for EWM-30.
Mean PAI across runs with different random seeds and the PAI of averaged predictions
differ because top-k selection is nonlinear. The discrepancy is explained in the
evaluation audit; this article uses only the audited calculation pipeline.

## 9. Results: The Strong Prior Wins

The result matches one of the preregistered scenarios: **EWM-30 significantly outperforms
boosting in all nine paired comparisons** (3 versions × 3 seeds, with every CI entirely
below zero).

![F13](figures/fig_F13_v2_matrix.png)

- **b1, temporal model:** PAI@5% of 5.60–5.84 across three seeds; paired differences
  of −2.4 to −2.6.
- **b2, model with urban features:** 5.36–5.51. Urban features do not improve the temporal
  model and slightly worsen its ranking.
- **b3, model with an EWM-30 correction:** unstable. The best run scores 5.87; the worst,
  0.007. Calibration deteriorates substantially: Brier scores of 0.47–0.82 versus 0.055
  for EWM-30. Learning a correction to a strong prior in this configuration degrades
  both ranking and probability accuracy.

Three conclusions follow. First, the strong simple prior is not merely a starting point
for improvement, but an upper bound on available predictability under this signal;
b3 shows that attempting to improve it without careful regularization can worsen results.
Second, adding urban features does not work in the full-forecast setting; their possible
role in cold start remains a question for Section 10, separate from the full-test results.
Third, boosting's underperformance alongside legacy LightGBM's score of 7.52 points to
the structure of the signal rather than the library: the moving average nearly exhausts
what is predictable about tomorrow at the cell level. Training takes seconds for all
three versions (0.7–2.4 seconds per seed); the main difficulty is sound evaluation,
not computation.

**The main finding: the experiment answers "yes" to the question of whether we can avoid
fitting a predictive model while retaining learned probability calibration, at least
until a more complex model can exploit information unavailable to the moving average.**
Next, we examine the best simple baseline's errors on the test days with the highest
and lowest PAI. The day-selection rule was fixed before inspecting the maps.

![F14](figures/fig_F14_error_atlas.png)

On its highest-scoring day (October 28, 2026), EWM-30 reaches a PAI of 10.4; on its
lowest-scoring day (October 2, 2026), 6.4. Lower performance is associated with incidents
in cells that usually have low activity: these appear as circles outside the blue top-5%
zone. Boosting attempted to explain these deviations using features but did not succeed.

## 10. Next: Deep Learning Experiments

In the configurations examined, boosting underperforms EWM-30. The v2 experiments also
include neural models. Their initial results on the same fixed test set differ: whereas
boosting trails EWM-30 by 2.4 PAI@5% or more, **neural networks that correct EWM-30 achieve
results close to the baseline**. For the best variant, the difference is −0.03 to −0.06
PAI@5%, and its CI includes zero. An identity check, consisting only of the prior,
reproduces the baseline to two decimal places.
A simple MLP without temporal or spatial structure performs slightly worse.
These results motivate further investigation of temporal and spatial structure.

![F15](figures/fig_F15_teaser.png)

The second article will examine the following questions using the same data,
fixed test set and paired CIs:

- **Graphs:** H3 adjacency, the road network and neighborhood-similarity graphs as ways
  to transfer information between cells beyond tabular features.
- **Cold start:** 511 cells with hidden history; POI and urban embeddings, gates and
  self-supervised pretraining compared with a static GBM (PAI@5% = 6.91).
- **End-to-end calibration:** the lesson from b3 is that corrections to a strong prior's
  logit require regularization and Brier-score monitoring; otherwise, both ranking
  and probability accuracy deteriorate.
- **The limits of simplicity:** if graphs also fail to produce a significant improvement
  over EWM-30, that too is a result: tomorrow's cell-level geography is almost exhausted
  by historical counts.

The first article's results demonstrate how competitive a simple baseline can be.
More complex models are not guaranteed to improve on it. If these data retain additional
signal beyond the moving average, its source is the structure of time, the city and
the graph.

### Reproducibility

Model identifiers in the experiment materials:

- **b1, temporal model:** `v2_b1_lightgbm_temporal`.
- **b2, model with urban features:** `v2_b2_lightgbm_spatial`.
- **b3, model with an EWM-30 correction:** `v2_b3_lightgbm_residual`.

Metric-calculation audit: `results/stshn_v2/evaluation_audit.md`.

---

### Ethical Framework

The maps represent the risk of *recorded incidents*, not the "criminality of people."
The data are sensitive to reporting behavior, population density and recording practices;
an empty cell is not necessarily a safe place. Only aggregated H3 cells are published,
without raw coordinates. The result is not a tool for automated sanctions or identifying
individuals.
