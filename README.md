# A-MFO-Net

A-MFO-Net was accepted for [SIGGRAPH Asia 2026 Technical Communications](https://doi.org/10.1145/3829339.3847831).

This repository contains the A-MFO-Net implementation for three-dimensional
server-room flow, pressure, and temperature forecasting. The repository includes selected figures and per-step
metrics from the 90% ACU extended-room benchmark and the 70% ACU thesis case.
The [CFD dataset](#data-and-environment), trained weights, and prediction trajectories are not included.

## Interactive data-center error map

[Explore the map](https://john1096.github.io/A-MFO-Net/) · [PDF](docs/c70s100/error-map.pdf) · [PNG](docs/c70s100/error-map.png) · [Per-step results](docs/c70s100/replay.csv) · [Numerical summary](docs/c70s100/summary.json)

This map uses a fresh 200-step rollout of the epoch-100 A-MFO-Net checkpoint `latest.pt` at 70% ACU output and 100% server load. **C70S100 is a historical training case.** The run-specific split check places it in the training set. The map shows how closely the checkpoint reproduces this case.

The model starts from the CFD initial state and predicts the interior for 10 seconds. At each 0.05-second update the reference supplies the 30,464 non-interior cell values. The map excludes those cells. Across the 57,295 predicted cells, volume-weighted RMSE was **0.143 °C** for temperature and **0.172 m/s** for the velocity vector.

Choose a field, a time and a height, or click **Locate largest error** to find the peak across the room. The full-interval view reports cellwise RMSE. The four snapshots show instantaneous error magnitudes.

[![A-MFO-Net temperature and velocity error at a height of 1.20 m and through the largest errors](docs/c70s100/error-map.png)](https://john1096.github.io/A-MFO-Net/)

## Full-room comparison with the archived thesis rollout

The table reports mean stepwise relative L2 over 200 steps. The all-cell rows include the prescribed boundaries, which contribute zero to the error numerator while their field values contribute to the reference norm.

| Evaluation | Cells | Combined velocity | Pressure | Temperature |
| --- | ---: | ---: | ---: | ---: |
| [Archived thesis metrics](metrics/thesis_c70s100/) | 87,759 | 3.6652% | 9.8217% | 0.5191% |
| Checkpoint replay, all cells | 87,759 | 3.6635% | 9.8309% | 0.5188% |
| Checkpoint replay, predicted cells | 57,295 | **4.7381%** | **11.7655%** | **0.6381%** |

The checkpoint closely reproduces the archived scores. The [comparison notes](metrics/thesis_c70s100/) document the remaining differences and the 20 saved field comparisons. The earlier [independent evaluation](https://github.com/John1096/A-MFO-Net/tree/b551bce9478cb53d53414f2af0c0abb9cc7d54ad/docs/c70s100) used a different checkpoint.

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
