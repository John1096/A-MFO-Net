# A-MFO-Net

A-MFO-Net was accepted for [SIGGRAPH Asia 2026 Technical Communications](https://doi.org/10.1145/3829339.3847831).

This repository contains the A-MFO-Net implementation for three-dimensional
server-room flow, pressure, and temperature forecasting. The repository includes selected figures and per-step
metrics from the 90% ACU extended-room benchmark and the 70% ACU thesis case.
The [CFD dataset](#data-and-environment), trained weights, and prediction trajectories are not included.

## Full-room thesis result at 70% ACU output

For the full-room study, server workload was 100% in all 13 CFD cases.
Eleven cases were used for training, 65% ACU output for validation, and
70% ACU output for the held-out test. The thesis evaluates the three-component
velocity vector, pressure and temperature on interior nodes against CFD.
The table gives the mean of the 200 stepwise relative L2 errors over 10 seconds.

| Model | Combined velocity | Pressure | Temperature |
| --- | ---: | ---: | ---: |
| A-MFO-Net (final) | **3.67%** | **9.82%** | **0.52%** |

The [rollout summary](metrics/thesis_c70s100/rollout_metrics_summary.txt)
records the unrounded values. The [per-step CSV](metrics/thesis_c70s100/rollout_metrics_per_step.csv)
gives each step's errors. The [timing log](metrics/thesis_c70s100/timing.txt)
records 66.834 s end to end, including I/O and error calculation, with 42.437 s
spent in model forward passes.

## Interactive data-center error map

[Open the interactive A-MFO-Net error map](https://john1096.github.io/A-MFO-Net/) · [PDF figure](docs/c70s100/error-map.pdf) · [PNG figure](docs/c70s100/error-map.png) · [Numerical results](docs/c70s100/summary.json)

This map shows a separate spatial analysis at the same 70% ACU operating
condition. The [spatial manifest](docs/c70s100/summary.json) identifies the
map's source files. A common checkpoint with the thesis rollout remains unverified.
Switch between temperature and velocity, move the height slider, or select **Locate largest error** to jump to the peak at the selected forecast time.

Across 200 forecast steps and 57,295 independently predicted cells, the volume-weighted root-mean-square error against CFD was **0.440 °C** for air temperature and **0.421 m/s** for the velocity vector. Scoring excludes cells whose boundary values were supplied from CFD. The highest cellwise temperature RMSE was above rack bank 3. The highest velocity RMSE was near the floor beside the hot aisle.

[![A-MFO-Net data-center error map showing temperature and velocity errors and their peak locations](docs/c70s100/error-map.png)](https://john1096.github.io/A-MFO-Net/)

## Model and initial settings

A-MFO-Net forecasts three velocity components, pressure, and temperature. The
graph encoder maps the mesh state onto a regular 3D grid, the Fourier neural
operator updates that grid, and the graph decoder returns predictions to the mesh.
Both graph stages use learned edge attention.

The settings below apply to the released **extended-room benchmark**. It uses
14 training cases, two validation cases, and one held-out case at 90% ACU output
and 100% server workload. The [full-room thesis evaluation at 70% ACU](metrics/thesis_c70s100/)
has its own results.

| Parameter | Initial setting |
| --- | --- |
| Optimizer | AdamW, initial learning rate 0.001, weight decay 0.000001 |
| Learning-rate schedule | Halve the learning rate every 50 epochs |
| Training | 100 epochs, batch size 2, FP32 |
| Random seeds | 42, 43, and 44 (one seed per reported run) |
| Graph | 8 nearest neighbors, 2 processor layers each in the encoder and decoder |
| Latent grid | 32 × 32 × 32, with 64 channels |
| Fourier operator | 4 layers, 12 modes per spatial axis, padding 8 |
| Graph attention | Hidden width 32, temperature 1.0 |

Training loss is computed on interior cells. The held-out evaluation covers 400
forecast steps on the complete mesh and uses prescribed boundary values at
each step. The [configuration](gnnfno_bc/config_amfo.yaml) and
[trainer](gnnfno_bc/train_gnn_fno_semibc.py) define these settings.

## Data and environment

The CFD dataset is too large to include in this repository. To request access,
email [etiu1096@gmail.com](mailto:etiu1096@gmail.com).
No data license is specified here.

Supply a local directory with the 17 case directories named in
`gnnfno_bc/c89_matched_benchmark_split.json`. Each case needs consecutive
`1_0.vtk`, `1_1.vtk`, … frames. The loader expects velocity, pressure, and
temperature arrays plus six-class `boundary_types` or `boundary_type` fields;
the accepted physical-array aliases are in `config_amfo.yaml`. The reader
supports cell and point arrays and converts boundary labels when necessary.

The original code ran in a PhysicsNeMo 26.03 GPU container. It imports
PyTorch, PhysicsNeMo, PyTorch Geometric, Hydra, OmegaConf, NumPy, SciPy,
PyVista, and VTK. Exact package versions and a clean-environment install have
not been verified for this draft. PhysicsNeMo's FNO implementation is an
external dependency; no third-party source is bundled.

From an environment with those dependencies and the dataset available:

```bash
python gnnfno_bc/train_amfo.py \
  --protocol submitted --seed 42 \
  --data-root /path/to/cfd-data --output-root /path/to/output --dry-run
python gnnfno_bc/train_amfo.py \
  --protocol submitted --seed 42 \
  --data-root /path/to/cfd-data --output-root /path/to/output
```

The entry point requires a new run directory. It writes
`amfo_<protocol>_seed<seed>/resolved_config.yaml`, the final checkpoint,
training and rollout metrics, and the test predictions beneath the output root.
The original trainer also writes `epoch_XXXX.pt` snapshots at the configured
checkpoint interval. Plan storage for those files when running this release.
Run the dry run first to inspect every resolved setting. Training requires
substantial GPU time and storage; the dry run does not load the CFD data.

To repeat the held-out boundary-conditioned rollout from a saved A-MFO-Net
checkpoint, use a new output directory:

```bash
python gnnfno_bc/infer_amfo.py \
  --run-dir /path/to/output/amfo_submitted_seed42 \
  --data-root /path/to/cfd-data --output-root /path/to/new-rollout
```

The trainer's `rollout_metrics_per_step.csv` covers all 400 steps. For extra
R² metrics on the retained VTK snapshots, run:

```bash
python gnnfno_bc/evaluate_rollout_r2.py \
  /path/to/new-rollout/test_rollout/big_room__cooling-090pct__server-100pct__frames-401 \
  /path/to/cfd-data/big_room__cooling-090pct__server-100pct__frames-401
```

That optional R² script evaluates only the VTK steps present; with the compact
setting it summarizes three prediction steps (20, 200, 400), not the full
trajectory.

## Source notes

The original trainer is retained intact for numerical fidelity. It contains
dormant attention and score-edge ablation switches used in earlier internal
studies. The public entry point pins the learned, aligned A-MFO-Net path and
does not expose another network. The C70 integrity module and score-edge
helpers are included because the original trainer imports them; their
separate study launcher and artifacts are not included.

The repository distributes the project implementation and excludes third-party source,
baseline implementations, checkpoints, and CFD frames. A source license has yet
to be selected.

The [extended-room results](metrics/README.md) include per-step metrics from
three 90% ACU runs. The [full-room thesis records](metrics/thesis_c70s100/)
contain the 70% ACU rollout metrics and timing. The [figure index](figures/)
identifies the experiment and quantities shown in each image.
