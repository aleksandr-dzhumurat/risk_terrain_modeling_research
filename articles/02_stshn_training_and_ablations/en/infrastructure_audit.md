# Partial compute-time audit

This sums the recorded wall-clock timers of CUDA epochs from one archived log. It does **not** measure total GPU hours, GPU utilization, or billed VM rental time.

Source: `remote_logs/crime_h3.run.log`.
SHA-256: `1a98b57ac1a605145b94efc3f58cef1a9a5cf85e055c887869ce02582db6d587`.

| Variant | Recorded epochs | Seconds | Hours |
|---|---:|---:|---:|
| a1_offset_holdout | 42 | 2605 | 0.724 |
| a2_poi_node | 42 | 2600 | 0.722 |
| a2_poi_node_holdout | 57 | 3532 | 0.981 |
| a3_poi_sim | 46 | 4394 | 1.221 |
| a3_poi_sim_holdout | 53 | 5085 | 1.413 |
| a4_poi_hyper | 45 | 2790 | 0.775 |
| a4_poi_hyper_frozen | 42 | 2604 | 0.723 |
| a4_poi_hyper_holdout | 31 | 1922 | 0.534 |
| a5_all_poi | 34 | 3238 | 0.899 |
| a5_all_poi_holdout | 54 | 5184 | 1.440 |
| **Total** | **446** | **33954** | **9.432** |

Each epoch is preceded by confirmation of `device cuda` for its variant/seed. Duplicate lines are excluded. Log timers are rounded to whole seconds; they do not replace GPU-utilization measurements. Dates in this log are incomplete, so its time span is not added to other log spans as billed uptime.

Other Lima/Chicago runs, setup, data transfers, separate evaluation stages, idle time, preemptions, and work absent from the archive are excluded. A complete H100 budget requires cloud usage/billing and instance-state history.

Reproduce from the repository root:

```bash
uv run python articles/02_stshn_training_and_ablations/audit_infrastructure.py
```
