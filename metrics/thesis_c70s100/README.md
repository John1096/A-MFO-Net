# A-MFO-Net full-room thesis rollout

These records document the final A-MFO-Net evaluation on the held-out case `c70s100` (70% ACU output, 100% server workload). Each of the 200 forecast steps covers 0.05 seconds of simulation time.

| Record | Contents |
| --- | --- |
| `rollout_metrics_per_step.csv` | One row per forecast step, with RMSE, relative L2 errors and step timings. |
| `rollout_metrics_summary.txt` | Case ID, rollout length, mean errors across forecast steps and rollout timing. |
| `timing.txt` | End-to-end and model-forward timing totals and means. |

The thesis defines each step's relative L2 error over the interior nodes in physical units, with atmospheric pressure as the pressure reference. The velocity norm includes all three components. The CSV stores relative L2 errors as fractions. The values below are their means over the 200 steps, multiplied by 100.

| Field | Mean relative L2 error | Thesis table |
| --- | ---: | ---: |
| Combined velocity | 3.665241% | **3.67%** |
| Pressure | 9.821680% | **9.82%** |
| Temperature | 0.5190683% | **0.52%** |

The full rollout took 66.833919 seconds, including I/O and metric calculation. The model forward passes took 42.437018 seconds in total. The standalone wall-clock total includes work outside the per-step timers.

The [spatial error maps](../../docs/c70s100/) cover the same operating condition. The spatial analysis manifest and the attached per-step CSV have different checksums. The [400-step extended-room benchmark](../README.md) uses a different held-out case.
