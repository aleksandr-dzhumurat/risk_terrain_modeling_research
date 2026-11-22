# Timers for the other architectures

These totals sum archived process/training durations. They are not billed H100 hours: timers have different scopes, parallel runs can overlap, and some metrics do not record the device. H3 CUDA confirmation is based on nonzero `peak_cuda_bytes`. Lima aliases, reused runs, and smoke tests are excluded.

| Track | Family / series | Timers | Seconds | Hours |
|---|---|---:|---:|---:|
| Chicago H3 | geo_h3_categories | 3 | 699.8 | 0.194 |
| Chicago H3 | geo_h3_category_graph | 3 | 1094.5 | 0.304 |
| Chicago H3 | geo_h3_category_seeds | 4 | 1275.1 | 0.354 |
| Chicago H3 | geo_h3_event_attention | 12 | 224.1 | 0.062 |
| Chicago H3 | geo_h3_h1 | 9 | 208.5 | 0.058 |
| Chicago H3 | geo_h3_h1b | 6 | 101.7 | 0.028 |
| Chicago H3 | geo_h3_h2 | 2 | 76.5 | 0.021 |
| Chicago H3 | geo_h3_h2b | 3 | 118.2 | 0.033 |
| Chicago H3 | geo_h3_h2c | 4 | 212.4 | 0.059 |
| Chicago H3 | geo_h3_h2c_taxi | 8 | 430.4 | 0.120 |
| Chicago H3 | geo_h3_h2c_taxi_od | 4 | 157.3 | 0.044 |
| Chicago H3 | geo_h3_h2c_taxi_od_attention | 4 | 180.6 | 0.050 |
| Chicago H3 | geo_h3_h2c_taxi_od_dual | 4 | 241.4 | 0.067 |
| Chicago H3 | geo_h3_h2c_taxi_od_temporal | 5 | 293.2 | 0.081 |
| Chicago H3 | geo_h3_history_capacity | 11 | 1006.8 | 0.280 |
| Chicago H3 | geo_h3_residual_history | 4 | 166.1 | 0.046 |
| Chicago areas | chi_autost_day_fixed | 2 | 9.0 | 0.003 |
| Chicago areas | chi_autost_day_learned | 2 | 12.0 | 0.003 |
| Chicago areas | chi_autost_day_no_contrast | 2 | 10.0 | 0.003 |
| Chicago areas | chi_autost_day_no_mobility | 2 | 8.0 | 0.002 |
| Chicago areas | chi_autost_day_no_poi | 2 | 10.0 | 0.003 |
| Chicago areas | chi_autost_day_random | 2 | 8.0 | 0.002 |
| Chicago areas | chi_cf_adj | 1 | 10.0 | 0.003 |
| Chicago areas | chi_cf_distance | 1 | 20.0 | 0.006 |
| Chicago areas | chi_cf_distance_final | 1 | 42.0 | 0.012 |
| Chicago areas | chi_cf_temporal | 1 | 10.0 | 0.003 |
| Chicago areas | chi_cookie_pm_concat | 2 | 8.0 | 0.002 |
| Chicago areas | chi_cookie_pm_mobility | 2 | 8.0 | 0.002 |
| Chicago areas | chi_cookie_pm_poi | 2 | 6.0 | 0.002 |
| Chicago areas | chi_cookie_pm_random | 2 | 6.0 | 0.002 |
| Chicago areas | chi_cookie_pm_shared | 2 | 8.0 | 0.002 |
| Chicago areas | chi_cookie_pm_shared_unique | 2 | 8.0 | 0.002 |
| Chicago areas | chi_cookie_pm_unique | 2 | 10.0 | 0.003 |
| Chicago areas | chi_dcrnn_adj | 1 | 11.0 | 0.003 |
| Chicago areas | chi_dcrnn_adj_final | 1 | 27.0 | 0.007 |
| Chicago areas | chi_dcrnn_od_bidir | 1 | 14.0 | 0.004 |
| Chicago areas | chi_dcrnn_od_fwd | 1 | 11.0 | 0.003 |
| Chicago areas | chi_deepcrime_crime_only | 2 | 149.0 | 0.041 |
| Chicago areas | chi_deepcrime_no_attention | 2 | 146.0 | 0.041 |
| Chicago areas | chi_deepcrime_no_coupling | 2 | 106.0 | 0.029 |
| Chicago areas | chi_graphst_day_full | 2 | 10.0 | 0.003 |
| Chicago areas | chi_graphst_day_no_adv | 2 | 10.0 | 0.003 |
| Chicago areas | chi_graphst_day_no_cross | 2 | 10.0 | 0.003 |
| Chicago areas | chi_graphst_day_no_mobility | 2 | 8.0 | 0.002 |
| Chicago areas | chi_graphst_day_no_poi | 2 | 10.0 | 0.003 |
| Chicago areas | chi_graphst_day_random | 2 | 7.0 | 0.002 |
| Chicago areas | chi_gwnet_adj_adp | 1 | 5.0 | 0.001 |
| Chicago areas | chi_gwnet_adj_adp_corrected | 2 | 10.0 | 0.003 |
| Chicago areas | chi_gwnet_adp_lr1e3_corrected | 2 | 10.0 | 0.003 |
| Chicago areas | chi_gwnet_adp_lr1e3_screen | 2 | 10.0 | 0.003 |
| Chicago areas | chi_gwnet_adp_lr3e4_corrected | 2 | 12.0 | 0.003 |
| Chicago areas | chi_gwnet_adp_lr3e4_screen | 2 | 12.0 | 0.003 |
| Chicago areas | chi_gwnet_adp_only | 1 | 6.0 | 0.002 |
| Chicago areas | chi_gwnet_adp_only_corrected | 2 | 11.0 | 0.003 |
| Chicago areas | chi_gwnet_adp_only_final | 1 | 12.0 | 0.003 |
| Chicago areas | chi_gwnet_od_adp | 1 | 6.0 | 0.002 |
| Chicago areas | chi_gwnet_od_adp_corrected | 2 | 11.0 | 0.003 |
| Chicago areas | chi_hafusion_mp_attention | 2 | 10.0 | 0.003 |
| Chicago areas | chi_hafusion_mp_concat | 2 | 8.0 | 0.002 |
| Chicago areas | chi_hafusion_mp_mobility | 2 | 8.0 | 0.002 |
| Chicago areas | chi_hafusion_mp_poi | 2 | 8.0 | 0.002 |
| Chicago areas | chi_hagen_fixed_final | 1 | 29.0 | 0.008 |
| Chicago areas | chi_hagen_fixed_graph | 1 | 11.0 | 0.003 |
| Chicago areas | chi_hagen_full | 1 | 17.0 | 0.005 |
| Chicago areas | chi_hagen_full_final | 1 | 50.0 | 0.014 |
| Chicago areas | chi_hagen_holdout_followup | 2 | 58.0 | 0.016 |
| Chicago areas | chi_hagen_interact_final | 1 | 28.0 | 0.008 |
| Chicago areas | chi_hagen_no_homophily | 1 | 18.0 | 0.005 |
| Chicago areas | chi_hagen_plain_final | 1 | 28.0 | 0.008 |
| Chicago areas | chi_ht_final | 1 | 32.0 | 0.009 |
| Chicago areas | chi_mcgru | 1 | 3.0 | 0.001 |
| Chicago areas | chi_mcgru_holdout_followup | 2 | 17.0 | 0.005 |
| Chicago areas | chi_mist_full | 1 | 7.0 | 0.002 |
| Chicago areas | chi_mist_noatt | 1 | 7.0 | 0.002 |
| Chicago areas | chi_mtgnn_learned | 1 | 6.0 | 0.002 |
| Chicago areas | chi_mtgnn_nomixhop | 1 | 5.0 | 0.001 |
| Chicago areas | chi_mtgnn_nomixhop_final | 1 | 10.0 | 0.003 |
| Chicago areas | chi_mtgnn_od_observed | 1 | 5.0 | 0.001 |
| Chicago areas | chi_region_context_control_none | 2 | 10.0 | 0.003 |
| Chicago areas | chi_static_categories | 1 | 5.0 | 0.001 |
| Chicago areas | chi_stgcn_adj | 1 | 4.0 | 0.001 |
| Chicago areas | chi_stgcn_adj_final | 1 | 7.0 | 0.002 |
| Chicago areas | chi_stgcn_permuted | 1 | 4.0 | 0.001 |
| Chicago areas | chi_stgcn_selfloops | 1 | 4.0 | 0.001 |
| Chicago areas | chi_sthsl_full | 1 | 5.0 | 0.001 |
| Chicago areas | chi_sthsl_nohyper | 1 | 5.0 | 0.001 |
| Chicago areas | chi_sthsl_nossl | 1 | 5.0 | 0.001 |
| Chicago areas | chi_stshn_nocross | 1 | 18.0 | 0.005 |
| Chicago areas | chi_stshn_nohyper | 1 | 192.0 | 0.053 |
| Chicago areas | chi_stshn_paper | 1 | 570.0 | 0.158 |
| Chicago areas | gru_L28 | 1 | 6.0 | 0.002 |
| Chicago areas | gru_L28_holdout_followup | 2 | 12.0 | 0.003 |
| Chicago areas | tcn_L28 | 1 | 8.0 | 0.002 |
| Lima Phase 2 | v3_g1 | 14 | 165.2 | 0.046 |
| Lima Phase 2 | v3_g2 | 14 | 196.0 | 0.054 |
| Lima Phase 2 | v3_h1 | 13 | 96.7 | 0.027 |
| Lima Phase 2 | v3_p1 | 9 | 0.0 | 0.000 |
| Lima Phase 2 | v3_p2 | 9 | 0.0 | 0.000 |
| Lima Phase 2 | v3_p3 | 14 | 68.4 | 0.019 |
| Lima Phase 2 | v3_u1 | 13 | 63.2 | 0.018 |
| Lima Phase 2 | v3_u2 | 13 | 320.0 | 0.089 |
| Lima Phase 2 | v3_u3 | 12 | 78.9 | 0.022 |
| Lima Phase 2 | v3_u4 | 14 | 95.7 | 0.027 |
| Lima v2 | v2_abl_stgcn_loops | 1 | 10.1 | 0.003 |
| Lima v2 | v2_abl_stgcn_rand | 1 | 10.2 | 0.003 |
| Lima v2 | v2_abl_stshn_nocross | 1 | 92.1 | 0.026 |
| Lima v2 | v2_abl_tcn_noprior | 1 | 7.3 | 0.002 |
| Lima v2 | v2_abl_tcn_shuffle | 1 | 11.9 | 0.003 |
| Lima v2 | v2_b1_lightgbm_temporal | 3 | 2.2 | 0.001 |
| Lima v2 | v2_b2_lightgbm_spatial | 3 | 2.9 | 0.001 |
| Lima v2 | v2_b3_lightgbm_residual | 3 | 3.1 | 0.001 |
| Lima v2 | v2_c1_poi | 3 | 10.2 | 0.003 |
| Lima v2 | v2_c2_poi_urban | 3 | 7.7 | 0.002 |
| Lima v2 | v2_c3_dual | 3 | 11.8 | 0.003 |
| Lima v2 | v2_c4_gated | 3 | 13.8 | 0.004 |
| Lima v2 | v2_c5_ssl | 3 | 20.3 | 0.006 |
| Lima v2 | v2_g1_road | 3 | 27.3 | 0.008 |
| Lima v2 | v2_g2_adaptive | 3 | 33.2 | 0.009 |
| Lima v2 | v2_g3_multiview | 3 | 37.2 | 0.010 |
| Lima v2 | v2_r1_offset_only | 3 | 4.6 | 0.001 |
| Lima v2 | v2_r2_mlp | 3 | 15.1 | 0.004 |
| Lima v2 | v2_r3_tcn | 3 | 25.7 | 0.007 |
| Lima v2 | v2_r4_stgcn | 3 | 26.8 | 0.007 |
| Lima v2 | v2_r5_stshn | 3 | 5172.7 | 1.437 |

## Totals by timer source

- Chicago H3: 1.802 hours of cumulative wall time.
- Chicago areas: 0.566 hours of cumulative wall time.
- Lima Phase 2: 0.301 hours of cumulative wall time.
- Lima v2: 1.541 hours of cumulative wall time.

Per-row sources and device evidence: [CSV](architecture_times.csv).
Do not add these values to billed uptime or other copies of the same runs. Changing the local archive changes audit coverage.

Reproduce: `uv run python articles/02_stshn_training_and_ablations/audit_architecture_times.py`.
