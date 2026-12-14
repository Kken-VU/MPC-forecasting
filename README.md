<h1 align="center"><a href="https://arxiv.org/abs/2612.11311">Motion Prior Conditioning for Visual Trajectory Forecasting</a></h1>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.11311"><img src="https://img.shields.io/badge/Paper-AAAI27-purple" alt="Paper PDF — AAAI 2027"></a>
  <a href="https://arxiv.org/abs/2612.11311"><img src="https://img.shields.io/badge/arXiv-2612.11311-b31b1b" alt="arXiv:2612.11311"></a>
</p>

<p align="center"><strong>Learning where motion matters.</strong></p>

MPC studies how spatial motion priors can guide visual trajectory forecasting. It brings visual context and sparse motion cues together to condition the prediction of future point trajectories, within an autoregressive trajectory forecasting framework.

## Motion insights

<table>
  <tr>
    <td align="center" width="50%"><strong>Motion insights</strong></td>
    <td align="center" width="50%"><strong>Architecture</strong></td>
  </tr>
  <tr>
    <td align="center" valign="middle"><a href="assets/motion_insights.png"><img src="assets/motion_insights.png" width="100%" alt="Initial observation, learned motion-prior maps and reference temporal-change maps across time."></a></td>
    <td align="center" valign="middle"><a href="assets/architecture.png"><img src="assets/architecture.png" width="100%" alt="Motion prior estimation and conditioning within an autoregressive trajectory forecasting architecture."></a></td>
  </tr>
</table>

**Where is the motion?** In the left panel, the initial image is followed by learned prior maps (top) and reference temporal-change maps (bottom), at timesteps 5, 10, …, 40. This diagnostic uses observations and tracked motion at each displayed timestep; it illustrates the learned estimator rather than an autonomous future rollout. The right panel shows the MPC architecture. Click either image to view it at full resolution.

MPC builds on a simple insight: **before predicting where a point will move next, the model should explicitly consider how motion-relevant its current spatial context is.** It combines scene appearance with observed point displacements to estimate spatial motion relevance, then uses that prior to condition the representations used for trajectory forecasting. This makes motion relevance an explicit cue for learning from limited training data.

## Installation

Use Python **3.11** and a CUDA GPU for full training and inference. Install a compatible CUDA PyTorch/torchvision pair first; then, from this repository:

```bash
python -m venv .venv
source .venv/bin/activate
# Install torch and torchvision for your CUDA environment, then:
python -m pip install -e .
python -m unittest discover -s tests -v
```

The backbone loads `facebook/dinov3-vitl16-pretrain-lvd1689m` from Hugging Face. Obtain access to that model and authenticate, or supply a populated local Hugging Face cache. Video evaluation also requires `ffmpeg` on `PATH`.

Dependencies are compatibility bounds, not a claim of full validation across every version. See [environment and validation](docs/reproduction.md#environment-and-validation).

## Model preparation

This source package does **not** bundle model weights or datasets; public weight downloads are not yet provided. Prepare the MPC weights and, optionally, the retrained baseline weights in separate run directories:

```text
checkpoints/
├── mpc/
│   ├── config.json
│   └── checkpoints/
│       └── checkpoint.pt
└── baseline/                  # optional
    ├── config.json
    └── checkpoints/
        └── myriad.pt
```

Copy `configs/mpc_main.json` to `checkpoints/mpc/config.json`. For the optional baseline, copy `configs/baseline.json` to `checkpoints/baseline/config.json` and save the corresponding retrained baseline weights as `myriad.pt`.

The baseline weights must match the retrained model used for the reference results below; an upstream pretrained model is not interchangeable with this baseline. The configuration is required for both models. Load only trusted checkpoints, since the loader also supports full training-state files.

## Predict your own motion

Provide an RGB image and `observed_points.npy`: a float array of shape **[2, N, 2]**, containing two observed positions for each point in normalized **(x, y)** coordinates in `[0, 1]`. The image corresponds to the first position timestep. `--fps` is the sampling rate between supplied positions.

```bash
python predict.py \
  --image /path/to/image.png \
  --points /path/to/observed_points.npy \
  --ckpt-path checkpoints/mpc/checkpoints/checkpoint.pt \
  --frames 32 --fps 30 --ensemble-size 5 \
  --out-path outputs/prediction
```

Outputs are `trajectories.npy` with shape `[ensemble, time, points, xy]` and an overlay of the **first sampled future**. No ground truth is used to select that illustration. The interface currently assumes a static camera.

## Training

Training uses video and point-track shards, combining a trajectory forecasting objective with motion-prior supervision. Prepare video/track shards as described in [data preparation](docs/reproduction.md#data-preparation).

Single GPU:

```bash
python train.py --config configs/mpc_main.json mpc \
  --tar-base /path/to/training_data \
  --out-dir outputs/mpc
```

Four-GPU training:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=4 \
  train.py --config configs/mpc_main.json mpc \
  --tar-base /path/to/training_data \
  --out-dir outputs/mpc
```

Configuration supplies training defaults; explicit command options override them. Runs save their effective `config.json`, training log and checkpoints under `outputs/mpc/<date>/<run>/`. Single-GPU training has a different global batch size from the four-GPU setup.

Use `configs/baseline.json` for the retrained baseline. Resume a full training-state checkpoint by adding:

```bash
--load-checkpoint /path/to/run/checkpoints/checkpoint.pt
```

Use the same configuration and data when resuming. Run `python train.py mpc --help` for all options. Training from the main preset starts without pretrained trajectory weights; DINOv3 supplies pretrained visual features.

## Evaluation

MPC and the baseline share the same dataset handling, trajectory sampling budget and scoring protocol. Dataset roots must include the original annotations, videos and cached TAPNext tracks; see [dataset layouts](docs/reproduction.md#evaluation-data).

```bash
python evaluate.py \
  --data-root /path/to/owm \
  --dataset-name owm \
  --ckpt-path checkpoints/mpc/checkpoints/checkpoint.pt \
  --out-path outputs/eval_owm \
  --ensemble-size 5 --ensemble-batch-size 5 \
  --flow-taylor-order 1
```

For Physion or Physics-IQ, change both `--data-root` and `--dataset-name` (`physion` or `physics-iq`). Add `--max-eval-samples 1` for a first smoke check. Add `--best-of-minutes 5` for the five-minute sampling protocol. Full evaluation can be expensive; begin with one sample.

To evaluate the optional baseline with the same protocol, use:

```bash
python evaluate.py \
  --data-root /path/to/owm \
  --dataset-name owm \
  --ckpt-path checkpoints/baseline/checkpoints/myriad.pt \
  --out-path outputs/eval_baseline_owm \
  --ensemble-size 5 --ensemble-batch-size 5 \
  --flow-taylor-order 1
```

Reference results (lower is better):

| Dataset | Videos | Baseline Best-5 | MPC Best-5 | Baseline Best-5Min | MPC Best-5Min |
| :-- | --: | --: | --: | --: | --: |
| OWM | 95 | 0.042363 | **0.037376** | 0.028465 | **0.025614** |
| Physics-IQ | 97 | 0.103955 | **0.102340** | 0.075109 | **0.073032** |
| Physion | 132 | 0.053170 | **0.045363** | 0.038562 | **0.031972** |

These values were recomputed from archived evaluation outputs, **not obtained by rerunning this reorganized package**. Historical training sources overlap OWM and some Physion evaluation scenes; these numbers should not be read as held-out generalization results. See the [training and evaluation guide](docs/reproduction.md) for the scoring protocol and usage instructions.

## Code map

| File | Purpose |
| :-- | :-- |
| `mpc/motion_prior.py` | Spatial prior from visual and sparse-motion cues |
| `mpc/conditioning.py` | Motion-conditioned point representations |
| `mpc/model.py` | Transformer, RF head and autoregressive rollout |
| `mpc/backbone.py` | DINOv3 visual features |
| `mpc/data.py` | Tracker shards and temporal-change supervision |
| `mpc/checkpoint.py` | Configuration-aware model loading |
| `train.py`, `evaluate.py`, `predict.py` | Training, benchmark evaluation and custom inputs |

See the [training and evaluation guide](docs/reproduction.md) for data preparation, dataset adaptation and execution checks.

## Acknowledgements and citation

We thank the **MYRIAD** and **Flow Poke Transformer** authors for openly sharing their code and research resources. Their model, training infrastructure and evaluation pipeline provide the foundation of this implementation. We retain their attribution and encourage readers to explore and cite the original work.

```bibtex
@inproceedings{baumann2026envisioning,
  title={Envisioning the Future, One Step at a Time},
  author={Stefan Andreas Baumann and Jannik Wiese and Tommaso Martorella and Mahdi M. Kalayeh and Bj{\"o}rn Ommer},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}

@inproceedings{baumann2025whatif,
  title={What If: Understanding Motion Through Sparse Interactions},
  author={Stefan Andreas Baumann and Nick Stracke and Timy Phan and Bj{\"o}rn Ommer},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2025}
}
```
