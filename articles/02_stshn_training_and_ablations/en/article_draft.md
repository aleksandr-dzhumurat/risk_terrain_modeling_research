# What Graph Neural Networks Add Beyond Event History: Experiments in Lima and Chicago

We tested recurrent, convolutional, graph, and hypergraph neural networks on open data from Lima and Chicago to address a key problem in **risk terrain modeling: identifying where urban crime risk is concentrated**. We wanted to find out whether these architectures add useful information beyond a simple, exponentially weighted history of events. Across two cities, we checked which gains held up in controlled comparisons and which improvements only produced a better static hotspot map.

![A conceptual city on a hexagonal grid, with local connections and groups of graph nodes.](figures/graph_city_hero_editorial_v1.png)

*Conceptual illustration of an urban graph, created with ImageGen. The geometry and connections are examples, not real city data.*

We can start without a neural network. Give each territory a counter: every day, slightly reduce its running value and add the previous day's event count.

```text
s_i(t) = α · s_i(t−1) + c_i(t−1),    α = 2^(−1/30) ≈ 0.9772
```

Here, `s_i(t)` is the prediction score for territory `i` on day `t`, `c_i(t−1)` is the number of recorded events there on the previous day, and `α` controls how much of the past history we keep. Each day, about 97.72% of the previous value is kept and yesterday's event count is added. The score ranks territories; it is neither a probability nor a calibrated event-count forecast.

This is **exponential smoothing, EWM-30**. Yesterday's events carry more weight than older ones, and their weight halves after 30 days: `α^30 = 1/2`. Old observations are not removed all at once: 30 is a half-life, not a window length.

This baseline combines stable hotspots with recent activity, without a graph, POI, or trained weights. Our question is **what do more complex models add beyond this weighted history?**

Results differed across settings: gains on community areas did not always hold on hexagons, and better category forecasts did not always improve total forecasts.

## 1. Three settings rather than one leaderboard

We predict **which parts of a city will have more recorded crimes on the following day**. Models use daily history for community areas or H3 cells, most of which are hexagons, and assign each territory a prediction score.

Each day, we select the highest-scoring territories within a spatial budget, such as 5% of city area. The **hit rate** is the share of the following day’s events captured there. We evaluate event-count accuracy separately from territorial ranking.

**PAI (Prediction Accuracy Index)** divides the captured-event share by the selected-territory share:

```text
PAI = share of events in selected territory / share of territory selected
```

If **5% of the area** contains **20% of events**, `PAI = 0.20 / 0.05 = 4`: event concentration is four times the average. `PAI = 1` means capture proportional to area. PAI is neither a percentage of correct predictions nor a probability of crime.

**PAI@5%** sets the target budget. A higher PAI means more events per unit of selected territory, but not necessarily more captured events if the selected areas differ.

**MAE (mean absolute error)** measures average absolute count error per territory and day. For predictions of 2 and 5 against actual counts of 1 and 3, `(1 + 2) / 2 = 1.5`. Lima’s binary probability errors are not comparable to Chicago’s count-MAE.

| Protocol | Space and period | Learning target | Main evaluation |
|---|---|---|---|
| Lima | 2,120 H3 resolution-8 cells; 302 days in 2026 | Binary labels for five categories and a separate overall `any` output | Event-count capture in the top 5% of cells |
| Chicago, community areas | 77 community areas; 2023/2024/2025 | Event counts, sometimes with category outputs | Selection of whole areas under an area budget |
| Chicago, H3 | 2,848 H3 resolution-9 cells; the same years | Counts per hexagon, or per category | Spatial PAI and MAE on a fixed grid |

Train fits weights, validation (Val) selects settings and checkpoints, and test evaluates them on a later period. Chicago uses 2023/2024/2025. Its test period was examined in earlier series and remains **exploratory**, so it cannot replace a new, unused test period. Lima’s main test covers 37 days, September 23–October 29, with additional temporal and geographic checks in some series.

L28 uses the previous 28 days, `[t−28,t)`, excluding forecast day `t`. Dynamic mobility edges also use past records. Event dates can differ from publication dates; without a reporting-delay audit, these are retrospective evaluations, not tests of a live service.

`hit@5%` uses a target budget of 5%, but selection rules differ. Lima selects 106 of 2,120 cells with denominator 0.05. Chicago’s unequal community-area polygons can exceed 5% when the last whole area is added; its H3 evaluator also accounts for area. **PAI is not directly comparable across these three protocols.**

**How to read comparisons.** A seed controls initialization and other random operations. An ensemble averages scores before selection; averaging per-seed metrics is different. Tables state which is used.

`Δ = +0.10 [−0.02; +0.22]` is model minus control with a 95% confidence interval. Paired bootstrap samples the same days or day blocks with replacement for both models. An interval containing zero establishes neither an advantage nor equality. It describes uncertainty for these predictions, not all future periods or initializations. Later H3 series use seven-day blocks; the historical Lima audit and early community-area comparisons resample individual days. Their intervals are not interchangeable, and many exploratory checks do not create independent confirmation.

*H3 resolution 9 has smaller cells than resolution 8. Cell-selection rules also differ between cities; grid shape alone does not make samples comparable.*

## 2. What we added to history

A **node** represents a territory; an **edge** defines information exchange. Physical edges connect neighbors, learned edges depend on network parameters, and a **hyperedge** joins a group of nodes through a shared representation. None proves a cause-and-effect relationship.

> **Model terms.** An embedding is a numerical representation; an encoder builds it, a backbone processes it, and a head produces predictions. MLP means multilayer fully connected network. Attention learns input weights, not causal explanations. GRU is recurrent; TCN applies convolutions along time.

OpenStreetMap (OSM) supplies urban context, including points of interest (POI). OD means published trip counts between origin and destination areas. Rideshare here refers to ride-hailing totals, not necessarily shared passenger trips.

| Group | Implemented variants | Possible additional signal |
|---|---|---|
| Temporal models | GRU, TCN, MLP, learned corrections to EWM | Order, recent changes, and nonlinear combinations of history |
| Spatiotemporal graphs | DCRNN, STGCN, Graph WaveNet, MTGNN, CrimeForecaster; a GraphSAGE pilot | Physical neighbors, diffusion, or learned territorial connections |
| Categories and hypergraphs | ST-SHN, HAGEN, ST-HSL, MiST, DeepCrime, multichannel GRU | Event-type history, channel mixing, and long-range spatial dependencies |
| Regional representations | HAFusion, AutoST, GraphST, CooKIE | Joint POI and mobility context, pretraining, and fusion |
| Hierarchical context | Hexagons ↔ community areas, area-level taxi/rideshare, OD variants | Additional information for larger spatial units |

![Three ways to connect territories: physical adjacency, learned connections, and a hypergraph.](figures/graph_types_editorial_v1.png)

*The same example nodes, with different ways of exchanging information. Colors and connections do not show training results.*

These are **our adaptations**, not full reproductions. Community-area models share a next-day count setup, with some original decoders and data sources omitted. AutoST/GraphST use daily adaptations and a shared downstream GRU. Lima’s `a0_paper` is an ST-SHN sketch; normalization, residual paths, loss, and evaluation domain differ from the original. [Appendix E](#architecture-diagrams) shows the source-paper architectures and adapter differences.

An **ablation** tests a component by changing or removing it. A retraining ablation trains the modified model again; an inference intervention changes predictions without retraining. A matched control keeps data, backbone, budget, and training conditions comparable. These tests answer different questions.

```mermaid
flowchart LR
    H["Event history"] --> T["Temporal control"]
    T --> G["Add spatial exchange"]
    T --> C["Add category history"]
    T --> X["Add POI / mobility"]
    G --> Q["Matched control, quality, and selection dynamics"]
    C --> Q
    X --> Q
```

## 3. Lima: one complex network was not enough

The Lima tensor contains **71,715 events** after excluding `violencia_familiar` and records outside the final grid. The window is 28 days. Its five channels are `hurto` (theft), `robo` (robbery), `vehiculo` (vehicle-related crimes), `estafa_extorsion` (fraud/extortion), and `otros` (other included categories). A separate `any` head predicts whether at least one event from these groups occurs. Training labels are binary, but capture evaluation counts every recorded event separately.

We began with ST-SHN: category vectors, H3 graph exchange, a hypergraph, and temporal updates. The operations matter for reproduction and are detailed in Appendix A. In the main comparison, our sketch, a simplified version of the authors' design, did not establish an advantage over EWM-30. Offset variants also add a prior: the smoothed historical frequency of positive days in a cell before the input window, added to the network prediction in log-odds space. Appendix A gives the formula.

| Historical evaluation on Lima's full test | PAI@5% |
|---|---:|
| EWM-30 | 8.248 |
| ST-SHN sketch, `a0_paper` | 8.170 |
| Sketch with a historical prior, `a1_offset` | 8.130 |
| Offset and all OSM branches, `a5_all_poi` | 8.080 |

*For the networks, these are mean metrics over three separately calibrated seeds. Calibration maps scores to probabilities using validation observations. This is not the PAI of an ensemble of averaged predictions. Source: [historical report](../../../data/lima/h3/res8/stshn/report_stshn.md).*

![Historical Lima point estimates, specific to this ST-SHN experiment series.](figures/fig_N01.svg)

EWM-30 uses all earlier history in the panel, while the sketch receives 28 days. The comparison therefore does not equalize history length.

[Lima v2](../../../results/stshn_v2/report.md) tested temporal models, spatial graphs, hypergraphs, and static/dual/gated models for hidden history. None established a statistically significant full-test advantage over EWM-30. The residual TCN versus EWM comparison, planned before test, gave **−0.052 [−0.142; +0.038]**.

[Phase 2](../../../results/phase2/report.md) tested near-repeat models using time and direct or road-network distance to recent events, plus neural and graph variants. The original full-grid comparison with EWM gave **−0.012 [−0.083; +0.055]**. This estimate is not a combined result across all temporal or geographic folds; the report lists those separate checks.

The situation changed under masked history, where some cells' own histories are hidden. In the first series, hiding history for 511 cells and adding direct OSM features increased point PAI from **4.05 to 7.11**; all OSM branches together reached **7.26**. In v2, a learned availability gate that switches between sources according to history availability showed a positive difference against static GBM in a comparison planned before the test: **+0.781 [+0.554; +0.999]**. This gain was measured on 511 cells with their own histories hidden, in comparison with static GBM. It shows the model’s value when local history is unavailable, but does not establish an advantage over EWM-30 where that history is available. Metrics and ensemble estimates from the Lima series must be read alongside the [audit](../../../results/stshn_v2/evaluation_audit.md) and [baseline reconciliation](../../../results/phase2/baseline_reconciliation.md).

Hidden cells are excluded from training loss but remain in the graph; their validation labels are used for model selection and calibration. The more accurate description is forecasting with **hidden local history**, rather than strict transfer to completely unseen territory. OSM includes roads, buildings, and land use as well as POI.

At prediction time, we replaced a cell’s 28-day history with another cell’s history, without retraining, and evaluated events in the original cell. This reduced PAI more than shuffling days within its own window. The test shows sensitivity to local history, but does not isolate day order: it also changes event levels and category mix. Offset swapping caused a large drop too. [Appendix D](#inference-diagnostics) gives the results and checkpoint-identity limitations; these interventions do not establish each block’s contribution after retraining.

## 4. Chicago community areas: beating EWM does not establish the value of a graph

Results differed at community-area level. With L28, the GRU ensemble reached **2.447 PAI**, TCN **2.416**, and EWM-30 **2.076**. The paired GRU improvement over EWM was **+0.371 [+0.345; +0.397]**.

Yet GRU's MAE was **7.30 versus EWM's 2.43**; TCN's was **88.61**. Territorial ranking improved, but count accuracy did not. GRU also selected the same set of areas on all 365 test days. A temporal encoder and a positive PAI difference therefore do not, by themselves, establish that daily dynamics helped.

### Physical and learned connections

| Community-area model | Test PAI@5% | What the control showed |
|---|---:|---|
| GRU | 2.447 | Shared baseline |
| DCRNN, final | 2.447 | Same selected territories as GRU every day |
| STGCN, final | 2.447 | Same result |
| MTGNN, selected final | 2.447 | Selected variant has no mix-hop propagation, which mixes information from nodes at different graph distances; this does not establish the graph block's value |
| CrimeForecaster, final | 2.447 | Same territorial selection as GRU |

*Finals average raw predictions over three seeds under one community-area protocol. Source: [Stage B](../../../data/chicago/reports/chicago_research/stage_b_screening.md).*

The models selected exactly the same areas each day, although full rankings and count errors could differ. This does not show that spatial dependencies are generally useless.

For Graph WaveNet, the best configuration on validation among five tested candidates, an adaptive-only variant, scored **2.435** on test versus GRU's **2.447**. The difference interval included zero, so an advantage over GRU was not established. Another configuration scored 2.530, but it cannot be selected using a test that has already been examined. See the [Graph WaveNet screening](../../../data/chicago/reports/chicago_research/stage_b_gwnet_corrected.md).

### Categories: a higher metric, a harder explanation

Self-supervised learning (SSL) uses an additional task built from the data themselves, rather than only future-event labels. An interaction head uses territory and category representations together. Crime-only means that only crime-related inputs are used.

| Adaptation: community-area event counts | Val PAI@5% | Test PAI@5% | Status |
|---|---:|---:|---|
| HAGEN, fixed backbone + interaction head | 2.577 | 2.652 | Three-seed ensemble |
| ST-HSL, local encoder only | 2.572 | 2.588 | Seed 0 |
| ST-HSL, hypergraph + SSL | 2.006 | 2.056 | Seed 0 |
| ST-SHN, paper-config adaptation | 1.972 | 2.057 | Seed 0 |
| ST-SHN without cross-category attention | 2.178 | 2.268 | Seed 0 |
| MiST with attention | 1.448 | 1.421 | Seed 0 |
| DeepCrime crime-only, full configuration | 2.113 | 2.293 | Seed 0; validation selected the no-attention variant |

*Sources: [Stage C](../../../data/chicago/reports/chicago_research/stage_c_v1.md), [DeepCrime](../../../data/chicago/reports/chicago_research/stage_c_deepcrime.md). Seed-0 rows are not three-seed finals. DeepCrime does not receive the unavailable 311 sources used by the original authors.*

HAGEN gained **+0.205 [+0.176; +0.234]** over GRU, but a simpler additive head gave a similar result. Each model’s selected set stayed constant across days, though sets could differ between models. The metric gain was reproduced; its mechanism was not established.

ST-HSL's best configuration was local, **without** the hypergraph or SSL. This supports checking additions separately rather than giving credit to the complete published design. ST-SHN's category macro-MAE, the unweighted mean of category-specific MAEs, was approximately **0.282**, close to EWM's **0.284**, despite weaker ranking by total events. Again, calibration and territorial selection gave different results.

DeepCrime's full configuration beat its no-attention variant on test but lost on validation. Without stable selection and repeats, this does not confirm attention's value. A block's name cannot replace a comparison planned before the test.

## 5. Regional representations: improving the map is not the same as improving dynamics

We next asked whether urban-environment representations built from POI and mobility would help. The daily AutoST, GraphST, and CooKIE adaptations fed frozen context into a shared downstream GRU. Their direct matched control received zeros instead of context features at the same input dimension; the earlier full-input GRU was an external reference with a different set of inputs.

*Table terms: fixed/learned describe connection structure; cross-view means exchange between sources; shared/unique mean common/source-specific information; concatenation joins vectors.*

| Regional representation | Val PAI@5% | Test PAI@5% | Mechanism control |
|---|---:|---:|---|
| AutoST, fixed | 2.753 | 2.848 | Above the learned variant |
| AutoST, learned | 2.708 | 2.773 | Learned structure did not improve on fixed |
| GraphST, full | 2.753 | 2.847 | Removing cross-view exchange did not change PAI |
| CooKIE, shared + unique | 2.320 | 2.377 | Below simple concatenation |
| CooKIE, concatenation | 2.418 | 2.471 | Simpler fusion was stronger |

*One seed; daily adaptations, not full reproductions of the authors' experiments. Source: [Stage D aggregate](../../../data/chicago/reports/chicago_research/stage_d_aggregate.md).*

Against the external GRU reference of 2.447, AutoST fixed gained **+0.401 [+0.382; +0.420]**. Its most frequent selected set appeared on **363 of 365 days**; GraphST full used one set on all 365. This supports better stable-map selection, not more accurate daily dynamics.

In the [HAFusion pilot](../../../data/chicago/reports/chicago_research/stage_d_hafusion_mp.md), attentive fusion did not establish a PAI advantage over concatenation. Additional context sometimes helped, but that did not establish benefits from learned connections, cross-view exchange, or complex fusion specifically.

We also tested the territorial-selection rule itself. Switching GRU from the standard selection that can go over the area budget to a knapsack solution, choosing whole areas for maximum expected hits under a strict 5% area limit, changed PAI **from 2.447 to 2.638**, without new information or training. HAGEN changed from 2.652 to 2.687. This is an [evaluator change](../../../data/chicago/reports/chicago_research/stage_d_multiview.md), not a new architecture; these values must not be mixed with standard results. GRU's hit rate fell from 0.1555 to 0.1305: concentration rose on a smaller area, while absolute capture fell.

## 6. Chicago hexagons: where the effect was easier to separate

Community-area aggregation hides differences within territories. We fixed a grid of **2,848 resolution-9 hexagons**, each with at least 30 training events in 2023. Grid membership cannot be changed after examining later years. Over three years, about 89.23% of events with known locations fell within this selected grid; the results apply to this selected grid, not the whole city.

### Physical neighbors versus local forecasting

We compared separately trained variants within each family: actual H3 edges, self-only processing, and rewired connections keeping the same node degrees, meaning the number of neighbors per node.

| H3 model, seed 0 | Test PAI@5%: exchange between nodes | Test PAI@5%: self-only |
|---|---:|---:|
| STGCN | 3.623 | 3.633 |
| Graph WaveNet fixed | 3.642 | 3.668 |
| CrimeForecaster | 3.659 | 3.706 |
| Graph WaveNet adaptive: learned versus self | 3.644 | 3.651 |
| MTGNN: learned versus self | 3.680 | 3.682 |

*Sources: [H1](../../../data/chicago/reports/geo_h3_h1/20261118T065533244249Z.md), [H1b](../../../data/chicago/reports/geo_h3_h1b/20261118T070618688247Z.md). The last two rows use learned connection matrices rather than physical H3 adjacency. All test estimates are exploratory.*

We found no consistent improvement from spatial exchange. Full-history EWM-30 reached **3.758** on the same grid but had more history than L28 models. Two comparisons therefore matter: whether a practical predictor can beat strong EWM, and whether a graph helps relative to its own self-only control. One does not replace the other.

### Category history provided a signal of its own

A more convincing positive result appeared without a graph. We compared two GRUs with identical category heads: one sees total history only, while the other also receives event-type histories. The main metric is macro PAI@5%: compute territorial selection and PAI separately for each of **15 named categories**, then take their unweighted mean. The pooled `other` channel, containing types that failed the training-coverage threshold, is excluded. Rare and common categories carry equal weight; this is not the PAI of a single total forecast.

| Input and model | Val macro PAI@5% | Test macro PAI@5% |
|---|---:|---:|
| Category EWM-30 L28 | 3.365 | 3.465 |
| Category GRU, total history only, seed 0 | 3.575 | 3.520 |
| Same GRU with category histories, seed 0 | 4.060 | 4.077 |

On test, category history gained **+0.557 [+0.521; +0.595]** over the matched total-history GRU. Repeats with seeds 1 and 2 gained **+0.548** and **+0.578**, respectively, with positive daily intervals. The gain held across three initializations. This is not a confidence interval over a distribution of seeds. See [screening](../../../data/chicago/reports/geo_h3_categories/20261118T073601642667Z.md) and [repeats](../../../data/chicago/reports/geo_h3_category_seeds/20261118T082233827729Z.md).

Useful category inputs do not imply a useful cross-category graph. Adding fixed H3 mixing later, the real graph beat rewired connections but did not establish an advantage over self-only: the validation difference was **−0.016 [−0.046; +0.013]**. Random exchange may have been harmful, while a local predictor remained a suitable control. See the [graph ablation](../../../data/chicago/reports/geo_h3_category_graph/20261118T075324989336Z.md).

Finally, a macro gain does not automatically transfer to total. In the initial screening, summing category predictions gave total PAI **3.643**, versus **3.674** for the direct total-GRU. Different tasks may need different heads and selection criteria.

## 7. POI, community areas, and trips: an extra input still has to prove its value

The Crimes table provides the target and its history. OSM describes the environment. Taxi/rideshare provide past flows and trip intensity, not labels of crimes inside trips. Each source has its own resolution.

On H3, we tested local POI with the same backbone and identical static-feature slots. The validation PAI change of **+0.004 [−0.007; +0.016]** did not establish an improvement. Frozen community-area HAFusion context also failed to beat zero and permuted controls. See [POI](../../../data/chicago/reports/geo_h3_h2/20261118T071458600634Z.md) and [area context](../../../data/chicago/reports/geo_h3_h2b/20261118T072300778043Z.md).

We connected area-level trips through clearly defined **hexagon ↔ community-area** links and kept OD between area nodes. This is a valid data hierarchy: an area-level flow does not become observed trips between particular hexagons.

![Two area nodes connected by observed OD, with hexagons linked to their areas through membership edges.](figures/graph_hierarchy_editorial_v1.png)

*Area-level flow provides context for hexagon forecasts. It does not specify observed trips between particular hexagons; the diagram uses no actual geographic data.*

The [taxi series](../../../data/chicago/reports/geo_h3_h2c_taxi/h2c_taxi_20261118T124237Z.md) compared local forecasting, area exchange, trip features, and their combination. On the first seed, taxi features added to area exchange had a positive validation effect, but the difference did not stay positive in both repeats. Later directed-OD variants, separate inbound/outbound channels, temporal weights, and attention **did not meet the validation criteria for further experiments**. Positive test contrasts for individual variants are not a reason to select them after viewing test results. See [OD direction](../../../data/chicago/reports/geo_h3_h2c_taxi_od/h2c_taxi_od_20261118T131002Z.md) and [OD attention](../../../data/chicago/reports/geo_h3_h2c_taxi_od_attention/h2c_taxi_od_attention_20261118T133026Z.md).

This does not imply trips are unrelated to crime. The narrower question was whether published area-level trip totals add predictive signal when local history is available, using a set message-pooling method and selected periods. Unknown publication delays also limit what we can conclude about real-time use.

## 8. A network as a correction to EWM

Another approach is to give GRU a strong EWM forecast and learn a small correction, instead of asking it to reconstruct a stable frequency map from scratch.

In the H3 series, residual models approached full-history EWM much more closely than direct GRUs. In the [event-history experiment](../../../data/chicago/reports/geo_h3_event_attention/h3_event_attention_20261118T142409Z.md), an L28 GRU correction with learned weights for window positions (lag-weighted) improved validation PAI by **+0.019…+0.022** across three seeds, each with a positive lower bound on its daily 95% interval. Test PAI was **3.767–3.773**, versus EWM's **3.758**; only one seed still had a positive interval.

Attention over the same history did not establish an advantage over the simpler lag-weighted correction. A variant with an attention correction reduced by half had small positive test intervals for all three seeds but did not establish an advantage over the original attention model. It is a possible candidate for testing on a new period, not confirmation of the attention mechanism.

All these corrections received the same area-level taxi features but no OD messages. Their comparison with EWM therefore measures the effect of **the entire additional predictor**, not taxi's contribution. Test MAE often remained slightly worse than EWM.

Increasing correction history to 56/112 days or adding older weekly aggregates also failed the validation criterion for improvement over L28. In this series, a longer window did not establish an advantage over the L28 correction; this is not a general claim that long history is useless. See [history capacity](../../../data/chicago/reports/geo_h3_history_capacity/h3_history_capacity_20261118T134744Z.md) and [residual history](../../../data/chicago/reports/geo_h3_residual_history/h3_residual_history_20261118T143658Z.md).

## 9. Infrastructure and compute budget

Heavy experiments ran on a preemptible Nebius VM with **one NVIDIA H100 80 GB HBM3**, 16 vCPUs, and 200 GB RAM. Code and pinned data were transferred from the local machine; completed runs were downloaded into directories that cannot be overwritten. See [instance records](../../../cloud_setup.log) and the [H100 queue log](../../../remote_logs/stage_d_aggregate_h100_20261118T062619Z.log).

**One archived CUDA ST-SHN log contains about 9.4 hours of recorded epochs alone. The available archive does not establish total H100 hours across all experiments.**

| What could be measured | Value | Meaning |
|---|---:|---|
| ST-SHN epochs with confirmed `device cuda` | 446 | Partial archive of the Lima series |
| Sum of those epoch timers | 33,954 seconds, or 9.43 hours | Epoch wall time, including stages covered by the timer; rounded to seconds |
| Total time the H100 was in use and billed rental time | Not established | Requires usage/billing and VM state history |

Other architectures have separately archived timers:

| Series | Total recorded wall time | Coverage |
|---|---:|---|
| Lima v2 | 1.541 hours | MLP, TCN, STGCN, residual ST-SHN, static/dual/gated and other variants; aliases/reuse excluded |
| Lima Phase 2 | 0.301 hours | Archived kernel/neural runs, folds, and ablations with `wall_seconds` |
| Chicago, community-area models | 0.566 hours | 114 unique completed remote runs with timers in logs |
| Chicago, H3 | 1.802 hours | Archived `training.json` for graph, category, mobility, and residual series |

These are **partial sums of recorded run times, not billed H100 hours**. Timers cover different stages, parallel runs may overlap, and some files do not identify the device. Setup, transfers, idle time, evaluation, and lost runs are not fully covered. The values cannot be added to 9.43 hours as an exact GPU budget or treated as time at 100% GPU utilization. The [compute audit](infrastructure_audit.md) and [architecture timers](architecture_times.md) give source records and counting rules.

Preemption can lose processes and disks, so checkpoints and completed results were downloaded regularly. A compute-efficiency comparison would require a separate benchmark with the same machine, batches, and timed stages.

## 10. What these architectures contributed

| Idea tested | Supported within the evaluated protocol | Not established |
|---|---|---|
| Temporal predictor | Community-area GRU/TCN improved PAI over EWM | That daily dynamics, rather than a constant map, caused the gain |
| Physical/learned graphs | Matched comparisons against local controls | Consistent benefits from exchange beyond local controls |
| Category history | H3 macro gains repeated across three seeds | Automatic total improvement, or graph benefits beyond categories |
| Urban representations | Daily AutoST/GraphST adaptations improved area selection | Benefits caused by a particular mechanism or daily dynamics |
| OSM with hidden history | Static context helped in Lima masked-history evaluation | General transfer to unseen territory |
| Area-level trips and OD | Explicit hierarchy and different message mechanisms tested | Consistent additional gains on validation and across seeds |
| EWM correction | Small positive H3 validation signal | Robustness on a new period, or separate attention/taxi contributions |

The search budget was limited: most Chicago screening runs use one seed, selected variants use three, and some positive results have separate repeats. Results on the reused Chicago test remain exploratory and need confirmation on a new period.

Zero in the data means no recorded entry, not proof of safety. Unpublished OD pairs do not become observed zeros. An OSM snapshot collected later does not guarantee the same objects existed on each forecast date. These limitations apply to every architecture.

The practical sequence was **strong local history → clearly defined additional signal → matched control → checks of count quality and selection dynamics → confirmation on a new period**. Reproduction requires pinned data, an evaluator, checkpoints, and predictions by seed, not just a final table.

The lesson is not that simple models always beat complex ones. Category history and regional representations did provide useful results within their protocols. But naming an architectural winner is easier than showing which component supplied the signal. That distinction determines the next experiment.

---

## Appendices: technical details and architecture diagrams

Appendices A–D describe the sketch design, differences in the authors' port, training, and the audit of historical numbers for **Lima ST-SHN**. This is a detailed example of one architecture. Appendix E covers the source-paper diagrams of all the families discussed and clearly identifies differences in our adapters. The [source index](sources.md) identifies the evidence supporting the new sections. Code and experiment configurations are in the [research repository](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

A fold is a separate time or geographic split used to check whether results hold across settings.

We first explain the notation. `B` is batch size, `T` history length, `R` the number of regions, `C` the number of categories, and `d` hidden-vector dimension. A logit is an output before conversion to probability; sigmoid maps it to 0–1. Log-odds expresses probability as the logarithm of its odds. A checkpoint is a saved model state; block checkpointing is a different technique, recomputing intermediate activations to save memory. A transductive protocol allows all nodes and their features to be used without training on test target labels; it is not strict transfer to new nodes.

In the Mermaid diagrams, an encoder encodes the input, a decoder produces an output sequence, GLU is a learned gating block that controls feature flow, and DCGRU is a GRU with graph diffusion. Skip/residual paths bypass some transformations. Scheduled sampling changes the proportion of true and predicted previous values fed to the decoder during training. These definitions describe published blocks; showing a block does not mean our adapter implements it in full.

### A.1. Sketch operations

This section describes the branch without `authors=True` in [`model.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/crime_h3/stshn/model.py). Let `B` be batch size, `T=28`, `R=2120`, `C=5`, and `d=16`. Each day's normalized event count is multiplied by a learned vector for its category. `[B,T,R,C]` becomes `[B,T,R,C,d]`. The category vector is shared across days and cells, but scaled by their input values. POI variants can add a projection of static cell features at this step; `a0_paper` has no such branch.

![Sketch: category embeddings, spatial layers, residual hypergraph, temporal layers, time summation, and two output heads.](figures/fig_N03.svg)

**Spatial routing.** On a directed edge `j → i`, each receiving-cell category vector provides a query, while source categories provide keys and values. Attention runs **over source categories on that edge**, not across the whole city or all neighbors at once. The configuration has four heads with four components each. The attention message is multiplied by the edge weight, then contributions are summed at the receiving cell. H3 edges use symmetric normalization `D⁻¹ᐟ² A D⁻¹ᐟ²`, and the graph includes self-loops. The sketch applies two spatial layers and sums the original representation and both layer outputs. Even before the hypergraph, this leaves paths that do not require moving between cells.

![Conceptual diagram: an ordinary edge connects two H3 cells; a hyperedge gathers messages from several cells and distributes them back.](figures/fig_N04.svg)

**Hypergraph.** Its mixing axis is different: membership weights `Ψ` have shape `[128,R]`. The network gathers regional states into hyperedge states `[B,T,128,C,d]`, then returns them to `[B,T,R,C,d]`. The sketch uses `abs(Ψ)`, separate normalization for the two directions, LeakyReLU, and residual addition to the original state. Non-neighboring cells can therefore exchange information. Here, `Ψ` connects **regions**; it should not be confused with a cross-category attention matrix. Categories mix in `TypeRouting`, whereas multiplication by `Ψ` preserves their axis. The diagram shows the idea, not learned Lima connections.

**Temporal updates.** Seven layers again use `TypeRouting` and the same H3 graph, but queries come from position `t`, while keys and values come from `t−1`. The first window position is unchanged; new messages are added to the others. This is not attention between arbitrary days: each layer advances messages by one step. After the stack, the model **sums** states across all 28 days. Residual paths and summation allow the network to extract features from window composition even without reliably learning order. How much of a gain depends on order is a question for experiments to answer, not a property of the diagram.

**Output.** `[B,R,C,d]` produces five category logits, one per channel. A separate linear head over each cell's concatenated `C×d` components computes the `any` logit. It is neither a sum of category probabilities nor a formula for the union of independent events. This sixth head provides spatial ranking. Offset variants add a learned coefficient times the cell's historical logit to each output logit before sigmoid.

Cost depends on more than parameter count. Across `M` directed edges, category attention handles `C×C` pairs per day and edge; attention arithmetic per layer is of order `B·T·M·C²·d`, excluding projections and message accumulation. Dense propagation through `Ψ` in both directions scales with cells times hyperedges. A small `d` therefore does not imply low peak memory. The code uses block checkpointing during training and small day batches during validation and test. These are implementation properties, not measured speed comparisons between models.

The historical offset uses positive days **before** the input window. If there are `n` such days, `m` positive ones, and the corresponding target's training frequency is `p_train`, the smoothed prior is `(m + 30·p_train)/(n + 30)`. After clipping, it is converted to log-odds and added to the network logit with a learned coefficient. This is positive-day frequency, not smoothed event counts; swapping offsets changes their cell assignment while preserving their values.

### A.2. Differences from the authors' implementation

The original [ST-SHN by Xia et al. (IJCAI 2021)](../../../docs/md/Xia_et_al_2021_ST-SHN_Spatial-Temporal_Sequential_Hypergraph_Network_for_Crime_Prediction.md) describes the architecture and authors' experiment. Despite its name, `a0_paper` implements a working sketch from the [archived plan](../../../docs/archive/st_shn_implementation_plan.md). `a0_authors` is our [port of key operations](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/crime_h3/stshn/model.py), checked against the authors' implementation. It is a port that matches the authors’ code for the blocks we checked, not a reproduction of the entire original sample, geometry, and evaluation. The historical report does not confirm a final comparable Lima test score for `a0_authors`.

![Differences between original code, sketch, and port: hypergraph placement, Ψ handling, temporal updates, loss, and data.](figures/fig_N05.svg)

| Component | Original code | `a0_paper` | Repository `a0_authors` |
|---|---|---|---|
| Spatial stack | Hypergraph inside each layer, with residual | One residual hypergraph after stack summation | Hypergraph inside each layer |
| `Ψ` | Signed weights without degree normalization | `abs(Ψ)` and normalization in both directions | Signed weights without degree normalization |
| Temporal step | Replace positions `1…T−1`; layer aggregation with division and temporal mean | Add messages; sum over time | Replace positions; layer aggregation with division and temporal mean |
| Loss | Positives and up to four sampled negatives per positive within a category | Weighted BCE over all available cells | Sampled loss instead of `pos_weight` |
| History and data | 30 days, global z-score; authors' grid and evaluation-cell filter | 28 days, per-channel z-score, H3 | Same local loader and configured window, not an automatic switch to 30 days |

Each difference changes the comparison. Repeated hypergraph propagation lets global messages mix with local features again; signed weights allow negative contributions that the sketch's nonnegative memberships cannot represent. Replacing temporal states and adding messages create different shortcuts from input to output. Negative sampling and full-grid weighted BCE distribute gradients differently, even if both give more weight to the rare class. None of these hypotheses explains a particular PAI loss without a controlled comparison changing only that block.

The practical reproduction rule is to check not only layer names, but also normalization axes, residual placement, reduction order, target generation, and metric domain. Correct tensor shapes, a working backward pass, and a reasonable-looking curve can still come from a different model on a different task. An adaptation's results should not be rejected just because it is not an exact port: they describe how specific mechanisms behaved on this dataset.

### B. Temporal protocol and training

Indices are zero-based and intervals half-open. Dates were checked against the [daily index](../../../data/lima/h3/res8/stshn/days.parquet) and [`day_splits`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/crime_h3/common.py).

| Purpose | Target-day indices | Dates, inclusive | Days |
|---|---|---|---:|
| Train | `[30, 212)` | January 31–July 31, 2026 | 182 |
| Validation | `[219, 258)` | August 8–September 15, 2026 | 39 |
| Test | `[265, 302)` | September 23–October 29, 2026 | 37 |

![Timeline: training, validation, and test targets are separated by two seven-day gaps; forecasts use the window before each target day.](figures/fig_N06.svg)

There are seven days between target ranges, but these are **target gaps**, not a ban on reading every record in those gaps. The first test forecast, for example, uses August 26–September 22: its window overlaps validation dates and the last gap but excludes September 23. As test evaluation advances, previously observed test days can enter later forecast inputs. This is rolling next-day evaluation, not a single 37-day forecast or weight fitting on test targets. Per-channel normalization statistics use days through the end of training, including initial history; `pos_weight` and the global offset prior use training targets. Static features are standardized across the entire fixed grid without timestamps or targets. This transductive choice matters when interpreting spatial holdout.

In training, approximately **8.66%** of day–cell pairs are positive for `any`, and **0.93%** for `vehiculo`. With this sparsity, predicting only zeros can easily produce high accuracy. The sketch uses `BCEWithLogitsLoss` with a separate positive-class weight `min(50, (1−p)/p)` for each output. Negatives are not sampled: loss covers all available cells and outputs. In masked-history training, hidden cells are excluded from loss and `pos_weight` calculation. Loss targets presence classification, whereas model selection rewards count-weighted event capture. These objectives are related but not identical.

Training days are shuffled each epoch. This changes optimization-step order; chronology inside each window is unchanged. According to the [configuration](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/crime_h3/config.yaml) and [training loop](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/crime_h3/stshn/train.py), each step takes one target day. The optimizer is AdamW with initial `lr=0.001` and `weight_decay=0.0001`; gradient norm is clipped to one, and learning rate is multiplied by `0.96` after each epoch. The default limit is 40 epochs, with patience six. The checkpoint is selected by **raw** validation PAI@5% for `any`. The latest snapshot used to resume training stores a different state from the best inference checkpoint; using one in place of the other changes the experiment.

![Archived a0_paper seed-0 run: mean training BCE and raw validation PAI@5% over 24 epochs; best validation at epoch 18.](figures/fig_N07.svg)

The figure shows one `a0_paper`, seed-0 log whose validation maximum matches the saved checkpoint. Epochs are numbered from one. Loss and PAI need not move together: loss sees all outputs and available cells, while PAI depends only on membership at the top of the `any` ranking. No test curve is needed here: test evaluates the checkpoint already selected.

After weight selection, the network produces `sigmoid(logit)` maps for every cell. An isotonic transformation is fitted on validation for each output and seed, then applied to test predictions. It is monotone but can create plateaus. The code adds a small `10⁻⁶·score` term to preserve order, yet `float32` rounding does not guarantee every distinction survives. On equal final scores, stable sorting favors the smaller cell index. For top-k evaluation, this is part of the metric definition, not just a formatting detail.

```mermaid
flowchart LR
    T["Train: daily windows and targets"] --> W["Fit weights"]
    W --> C["Select checkpoint"]
    V["Validation: raw PAI"] --> C
    C --> I["Maps from selected checkpoint"]
    I --> A["Fit isotonic calibration on validation"]
    A --> E["Evaluate calibrated maps on test"]
    Y["Test targets"] --> E
```

### C. Why −0.078 is not −0.023

The table calibrates each seed separately, selects its top 5%, and averages three PAIs. The paired analysis first averages **raw predictions** over three seeds, builds one map per day, and compares it with the saved **calibrated** EWM-30 map. Averaging scores before selecting 106 cells is not the same as selecting three sets of 106 cells, evaluating them, and then averaging results. For raw `a0_paper` predictions, `mean(PAI across seeds) = 8.1797`, while `PAI(mean predictions) = 8.2241`. Calibrated ranking adds another difference.

![Two calculation paths: −0.078 from table means versus −0.0234 from a paired comparison of one ensemble map with EWM-30.](figures/fig_N13.svg)

The [audit](../../../results/stshn_v2/evaluation_audit.json) reproduced **−0.0234 [−0.1383; +0.0870]**. For each of 10,000 repeats, the evaluator samples the same days with replacement for both models, retaining each whole daily slice; these are not multiday blocks. It sums hits and events and then computes the PAI difference. The interval describes the selected ensemble and this day-resampling method. It does not include variability from new initializations or guarantee that serial dependence between days is accounted for. The interval crosses zero, so this comparison establishes no reliable advantage. Attaching it to −0.078 or declaring equivalence would be wrong. The audit's `a0_paper` versus `a1_offset` check is a useful control: on identical raw records, mean differences and the difference of means agreed at **+0.0390**; changing aggregation produced a paired estimate of **+0.1123**.

File versions create another issue. With current working-archive arrays, the same 37 days, and the same evaluator, the `a0_paper` ensemble scores 8.2054 rather than the historical audit's 8.2241. Saved EWM-30 scores 8.2475, and the current paired difference is **−0.0421 [−0.1603; +0.0683]**. This interval also crosses zero, but it does **not** reproduce the historical value. The exact reason why the prediction versions differ has not been established. We therefore do not substitute current daily series into the historical comparison figure or replace the report's numbers with them.

<a id="inference-diagnostics"></a>

### D. What remains of the historical inference diagnostics

The historical report's trained-model ablations table has a control of 8.189. The original checkpoint's variant, seed, and hash are unconfirmed; we do not automatically attribute it to `a0_paper` or `a1_offset`. Weights were not retrained after interventions.

| Intervention | PAI@5% | Drop: clean − perturbed, 95% CI |
|---|---:|---|
| Clean | 8.189 | Control |
| Shuffle days | 8.184 | +0.005 [−0.039; +0.046] |
| Self-loops only | 8.124 | +0.066 [−0.040; +0.167] |
| Zero hypergraph | 8.217 | −0.028 [−0.124; +0.068] |
| Zero normalized input | 7.988 | +0.201 [+0.074; +0.322] |
| Another cell's window | 7.674 | +0.515 [+0.330; +0.699] |
| Another cell's offset | 3.453 | +4.736 [+4.464; +5.008] |

![Historical inference diagnostics of one solution with incomplete checkpoint identification.](figures/fig_N09.svg)

Zero after normalization is a placeholder near the training mean, not no events. Swapping offsets breaks prior-to-cell assignment; the damage cannot be treated as a gain from adding a prior over a retrained control. Removing ordinary edges leaves the hypergraph, and zeroing the hypergraph leaves ordinary edges. Ranking stability requires per-cell predictions after every intervention, which are not available in the confirmed historical set.

<a id="architecture-diagrams"></a>

### E. Architectures from the source papers

The diagrams below are simplified reconstructions of block flow from primary papers in `docs/md/`. They are not diagrams of every one of our adapters. Each clearly states the implementation differences. Solid arrows indicate feature or state flow; dashed arrows indicate an auxiliary training relationship or constraint. Only paths essential to explaining residuals, skips, and auxiliary losses are shown. Layer counts and tensor shapes depend on configuration and are not specified by these diagrams.

<a id="arch-dcrnn"></a>

#### DCRNN

Source: [Li_et_al_2018_DCRNN_Diffusion_Convolutional_Recurrent_Neural_Network](../../../docs/md/Li_et_al_2018_DCRNN_Diffusion_Convolutional_Recurrent_Neural_Network.md), §2: diffusion convolution, sequence-to-sequence forecasting.

```mermaid
flowchart LR
    X["Node signal history"] --> E["Encoder: stacked DCGRU"]
    A["Directed graph"] --> D["Bidirectional diffusion convolution"]
    D --> E
    D --> R["Decoder: DCGRU"]
    E -->|"final states"| R
    R --> Y["Future signal sequence"]
    S["Scheduled sampling during training"] -.-> R
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our community-area adapter uses next-day counts and a shared head; it does not reproduce the original multistep decoder with scheduled sampling.

<a id="arch-stgcn"></a>

#### STGCN

Source: [Yu_Yin_Zhu_2018_STGCN_Spatio-Temporal_Graph_Convolutional_Networks](../../../docs/md/Yu_Yin_Zhu_2018_STGCN_Spatio-Temporal_Graph_Convolutional_Networks.md), §3: temporal gated convolution, graph convolution, ST-convolutional block.

```mermaid
flowchart LR
    X["Node history"] --> T1["Temporal convolution + GLU"]
    T1 --> G["Spectral graph convolution"]
    A["Predefined graph"] --> G
    G --> T2["Temporal convolution + GLU"]
    T2 --> B["Next ST block"]
    B --> O["Output block"] --> Y["Forecast"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** We test H3/community-area supports, self-only processing, and rewired links. The output is adapted to the next day rather than the original traffic task.

<a id="arch-graph-wavenet"></a>

#### Graph WaveNet

Source: [Wu_et_al_2019_Graph_WaveNet_for_Deep_Spatial-Temporal_Graph_Modeling](../../../docs/md/Wu_et_al_2019_Graph_WaveNet_for_Deep_Spatial-Temporal_Graph_Modeling.md), §3: adaptive dependency matrix, spatial-temporal layers.

```mermaid
flowchart LR
    X["Node history"] --> P["Input projection"]
    P --> T["Gated dilated causal convolution"]
    T --> G["Graph convolution"]
    F["Predefined supports"] --> G
    E["Learned node embeddings"] --> A["Adaptive adjacency matrix"] --> G
    G --> B["Following blocks: residual paths"]
    T --> S["Skip aggregation"]
    B --> S --> H["Output projections"] --> Y["Forecast"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our experiments vary fixed/adaptive supports and the count head. The diagram shows the architecture from the source paper.

<a id="arch-mtgnn"></a>

#### MTGNN

Source: [Wu_et_al_2020_MTGNN_Connecting_the_Dots_Multivariate_Time_Series_Forecasting_with_GNN](../../../docs/md/Wu_et_al_2020_MTGNN_Connecting_the_Dots_Multivariate_Time_Series_Forecasting_with_GNN.md), §3: graph learning, mix-hop propagation, dilated inception.

```mermaid
flowchart LR
    N["Node embeddings / attributes"] --> A["Graph learning: directed top-k links"]
    X["Multivariate history"] --> P["Input projection"]
    P --> T["Gated dilated inception"]
    T --> G["Mix-hop propagation"]
    A --> G
    G --> B["Following temporal + graph blocks"]
    T --> S["Skip paths"]
    B --> S --> O["Output module"] --> Y["Forecast"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Mix-hop is disabled in the selected community-area final. This result cannot establish the benefit of the graph block shown here.

<a id="arch-crimeforecaster"></a>

#### CrimeForecaster

Source: [Sun_et_al_2020_CrimeForecaster_Crime_Prediction_by_Exploiting_Geographical_Neighborhoods](../../../docs/md/Sun_et_al_2020_CrimeForecaster_Crime_Prediction_by_Exploiting_Geographical_Neighborhoods.md), Method: geographical neighborhoods, DCGRU encoder–decoder.

```mermaid
flowchart LR
    GEO["Regional geography"] --> A["Geographic neighborhood weights"]
    X["Crime history"] --> E["Encoder: stacked DCGRU"]
    A --> E
    E -->|"regional states"| D["Recurrent decoder"]
    A --> D
    D --> Y["Regional crime forecast"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our next-day adapter retains the diffusion/GRU idea; the complete original encoder–decoder is not the common runner contract.

<a id="arch-hagen"></a>

#### HAGEN

Source: [HAGEN_Homophily_Aware_Graph_Convolutional_Recurrent_Network_for_Crime_Forecasting](../../../docs/md/HAGEN_Homophily_Aware_Graph_Convolutional_Recurrent_Network_for_Crime_Forecasting.md), Method: homophily-aware graph learning, diffusion convolution, GRU, MLP decoder.

```mermaid
flowchart LR
    N["Regional representations"] --> L["Homophily-aware graph learning"]
    H["Homophily constraint"] -.-> L
    L --> A["Learned weight matrix"]
    X["Crime history"] --> R["DCGRU: diffusion convolution inside GRU"]
    A --> R
    R --> M["MLP decoder"] --> Y["Forecast"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our multiplicative context×category head is an adaptation, not an original block. The strong variant uses a fixed graph; the head effect is tested separately from graph learning.

<a id="arch-st-shn"></a>

#### ST-SHN

Source: [Xia_et_al_2021_ST-SHN_Spatial-Temporal_Sequential_Hypergraph_Network_for_Crime_Prediction](../../../docs/md/Xia_et_al_2021_ST-SHN_Spatial-Temporal_Sequential_Hypergraph_Network_for_Crime_Prediction.md), Method: multi-channel routing, spatial hypergraph propagation, temporal relation learning.

```mermaid
flowchart LR
    X["History: time × region × category"] --> E["Category embeddings"]
    E --> S["Spatial multi-channel routing"]
    A["Geographic adjacency"] --> S
    S --> H["Hypergraph inside spatial layer"]
    PSI["Learned matrix Ψ"] --> H
    H --> L["Spatial-layer aggregation"]
    L --> T["Sequential temporal routing updates"]
    A --> T
    T --> P["Temporal-representation aggregation"]
    P --> Y["Category predictions"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** The diagram follows the authors’ block flow. In the Lima sketch, the hypergraph follows the spatial stack, Ψ is nonnegative and normalized, and temporal residuals/reductions differ; see Appendix A.

<a id="arch-st-hsl"></a>

#### ST-HSL

Source: [Li_et_al_2022_ST-HSL_Spatial-Temporal_Hypergraph_Self-Supervised_Learning_for_Crime_Prediction](../../../docs/md/Li_et_al_2022_ST-HSL_Spatial-Temporal_Hypergraph_Self-Supervised_Learning_for_Crime_Prediction.md), §III.B–E: multi-view spatial-temporal convolution, hypergraph, dual-stage self-supervision.

```mermaid
flowchart LR
    X["Crime tensor"] --> E["Type embeddings"]
    E --> S["Type-aware spatial convolution"]
    S --> T["Temporal convolution"]
    T --> L["Local representations"]
    L --> H["Learned global hypergraph"]
    H --> G["Global representations"]
    L --> P["Prediction module"]
    G --> P --> Y["Crime prediction"]
    L -.-> SSL["Dual-stage self-supervision"]
    G -.-> SSL
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our community-area local encoder uses GRU rather than the original convolutional multiview encoder. SSL is simplified to a DGI-style task. These are major differences from the original design, not an exact port.

<a id="arch-mist"></a>

#### MiST

Source: [MiST-A_Multiview_and_Multimodal_Spatial-Temporal_Learning_Framework_for_Citywide_Abnormal_Event_Forecasting](../../../docs/md/MiST-A_Multiview_and_Multimodal_Spatial-Temporal_Learning_Framework_for_Citywide_Abnormal_Event_Forecasting.md), §3.1–3.4: context-aware recurrence, multimodal fusion, conclusive recurrent network.

```mermaid
flowchart LR
    X["Region and category history"] --> R["Context-aware recurrent encoding: LSTM"]
    R --> V["Spatial, temporal, and category representations"]
    V --> F["Attention-based multimodal pattern fusion"]
    F --> C["Conclusive recurrent network"]
    C --> M["Fully connected predictor"] --> Y["Future abnormal events"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our community-area implementation uses GRU recurrent blocks rather than the authors’ LSTMs. Inputs and the count target are also restricted to available data.

<a id="arch-deepcrime"></a>

#### DeepCrime

Source: [Huang_et_al_2018_DeepCrime_Attentive_Hierarchical_Recurrent_Networks_for_Crime_Prediction](../../../docs/md/Huang_et_al_2018_DeepCrime_Attentive_Hierarchical_Recurrent_Networks_for_Crime_Prediction.md), §2.2, §3.1–3.4: region-category encoder, hierarchical recurrence, attention, MLP.

```mermaid
flowchart LR
    P["POI"] -.-> E["Region / category embeddings and category weights"]
    C["Crime sequence"] --> RC["Crime GRU"]
    A["Urban anomaly sequence"] --> RA["Anomaly GRU"]
    E --> RC
    E --> RA
    RC --> R["GRU linking the two sequences"]
    RA --> R
    R --> T["Temporal attention"]
    E --> M["MLP occurrence predictor"]
    T --> M --> Y["Probabilities by region and category"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our crime-only variant has no 311/urban-anomaly sequence and does not reproduce the authors’ full external-data collection; its output is next-day counts.

<a id="arch-hafusion"></a>

#### HAFusion

Source: [Sun_et_al_2024_HAFusion_Urban_Region_Representation_Learning_with_Attentive_Fusion](../../../docs/md/Sun_et_al_2024_HAFusion_Urban_Region_Representation_Learning_with_Attentive_Fusion.md), §IV.A–B, §V: HALearning, ViewFusion, RegionFusion.

```mermaid
flowchart LR
    X["Feature matrices for multiple views"] --> H["HALearning: intra-view + inter-view feature learning"]
    H --> Z["View-specific region embeddings"]
    Z --> V["DAFusion: ViewFusion"]
    V --> R["DAFusion: RegionFusion"]
    R --> E["Final region embeddings"]
    E --> D["Downstream task predictor"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** We use available POI/OD views and frozen context with a downstream GRU. The GRU is our predictor, not a required component of the original HAFusion.

<a id="arch-autost"></a>

#### AutoST

Source: [Zhang_et_al_2023_AutoST_Automated_Spatio-Temporal_Graph_Contrastive_Learning](../../../docs/md/Zhang_et_al_2023_AutoST_Automated_Spatio-Temporal_Graph_Contrastive_Learning.md), Method: heterogeneous region graph, parameterized view generator, contrastive learning.

```mermaid
flowchart LR
    X["POI + mobility + geography"] --> G["Heterogeneous region graph"]
    G --> A["Parameterized graph-view generator"]
    A --> V1["Augmented view 1"]
    A --> V2["Augmented view 2"]
    V1 --> E1["GNN encoder"]
    V2 --> E2["GNN encoder with shared weights"]
    E1 -.-> L["Contrastive objective"]
    E2 -.-> L
    E1 --> Z["Region representations"] --> D["Downstream task"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our daily adapter is limited to available POI/mobility and uses a shared downstream GRU; fixed/learned/no-contrast are separate ablations. The diagram does not claim a full reproduction.

<a id="arch-graphst"></a>

#### GraphST

Source: [Spatial_Temporal_Graph_Learning_with_Adversarial_Contrastive_Adaptation](../../../docs/md/Spatial_Temporal_Graph_Learning_with_Adversarial_Contrastive_Adaptation.md), Method: adversarial graph augmentation, hard samples, cross-view contrastive learning.

```mermaid
flowchart LR
    X["Multiple region-relation views"] --> G["Region graphs"]
    G --> A["Adversarial contrastive adaptation"]
    A --> V["Graph augmentations and hard samples"]
    V --> E["Graph encoders"]
    E -.-> L1["Adversarial / contrastive training"]
    E -.-> L2["Cross-view contrastive objective"]
    E --> Z["Region representations"] --> D["Downstream task"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our daily adaptation uses frozen context and a shared GRU. The full/no-adv/no-cross variants test selected mechanisms within this restricted adapter.

<a id="arch-cookie"></a>

#### CooKIE

Source: [Namgung_et_al_2025_Less_is_More_Multimodal_Region_Representation_via_Pairwise_Inter-view_Learning](../../../docs/md/Namgung_et_al_2025_Less_is_More_Multimodal_Region_Representation_via_Pairwise_Inter-view_Learning.md), §2: modality encoders, intra-view pretraining, pairwise inter-view information factorization.

```mermaid
flowchart LR
    X["Urban data modalities"] --> E["Separate encoder per modality"]
    E --> I["Intra-view pretraining: region discrimination"]
    I --> P["Pairwise inter-view learning"]
    P --> S["Shared information"]
    P --> U["Modality-unique information"]
    S --> Z["Final region representations"]
    U --> Z
    Z --> D["Downstream prediction"]
    classDef default fill:#f2f7f3,stroke:#287f79,color:#253d42,stroke-width:1.4px;
```

**Our adaptation.** Our pairwise model uses available POI/mobility views and a shared downstream GRU. It must not be treated as an exact implementation of every original mutual-information estimator and modality.

