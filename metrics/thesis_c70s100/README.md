# A-MFO-Net full-room thesis rollout

These records document the archived A-MFO-Net evaluation on the historical training case `c70s100` (70% ACU output, 100% server workload). Each of the 200 forecast steps covers 0.05 seconds of simulation time.

| Record | Contents |
| --- | --- |
| `rollout_metrics_per_step.csv` | One row per forecast step, with RMSE, relative L2 errors and step timings. |
| `rollout_metrics_summary.txt` | Case ID, rollout length, mean errors across forecast steps and rollout timing. |
| `timing.txt` | End-to-end and model-forward timing totals and means. |

The archived CSV scores all 87,759 cells in physical units after boundary values have been supplied. This scoring population was verified against the original per-step errors and archived fields. The velocity norm includes all three components. The CSV stores relative L2 errors as fractions. The values below are their means over the 200 steps, multiplied by 100.

| Field | Mean relative L2 error | Thesis table |
| --- | ---: | ---: |
| Combined velocity | 3.665241% | **3.67%** |
| Pressure | 9.821680% | **9.82%** |
| Temperature | 0.5190683% | **0.52%** |

The full rollout took 66.833919 seconds, including I/O and metric calculation. The model forward passes took 42.437018 seconds in total. The standalone wall-clock total includes work outside the per-step timers.

## Checkpoint replay

[Interactive error map](https://john1096.github.io/A-MFO-Net/) · [Results by step](../../docs/c70s100/replay.csv) · [Summary and checkpoint digest](../../docs/c70s100/summary.json)

The map uses a fresh rollout from the saved epoch-100 weights and the five normalization means and standard deviations in `latest.pt`. The checkpoint has 226,649,257 parameters and attention in both the encoder and decoder. The replay used a GeForce RTX 2080 Ti. The checkpoint does not identify its original GPU.

The archived evaluation selected C70S100 by name. The historical split check for `ver2_k3_14train_2val_bs2` places C70S100 in training and excludes it from testing. The original full training log has not been recovered. Treat these results as a training-case replay. The older independent evaluation and the 400-step extended-room benchmark use different checkpoints.

The first frame is the initial condition. At each subsequent time the model predicts the next state from its previous prediction, then the CFD reference supplies all five components in non-interior cells. The replay uses the same 57,295-cell flow mask as the archived predictions. None of the 3,387 audited ceiling solids enter the map.

The replay and the archived metrics are close but differ slightly. Across the 20 available historical prediction snapshots, mesh ordering, geometry and boundary features agreed exactly. The largest RMS discrepancies between new and archived predictions on the interior were 0.000969 m/s for the velocity vector, 0.001182 °C for temperature and 0.179 Pa for pressure, rounded up. All 200 archived step scores remain unchanged.

### How to read the new CSV

The `all_pct` and `archived_all_pct` columns reproduce the original single-precision scoring convention. The `all_float64_pct` and `interior_pct` columns calculate the ratios in double precision. Each field uses the norm of its CFD reference at that step. Velocity includes three components. These percentages use equal cell weights. The `interior_rmse` columns use equal cell weights and physical units.

The map instead pools **squared** errors with cell-volume weights over the predicted cells and all 200 positive times, taking a single square root. Its four snapshots display cellwise absolute temperature error and Euclidean velocity-vector error. The color scales saturate at each field’s 99th percentile over cellwise full-interval RMSE values. Cell readouts retain the full values.

The [extended-room benchmark](../README.md) covers a separate 90% ACU operating point.
