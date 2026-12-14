# Training and evaluation guide

This guide explains how to reuse the data interface and training/evaluation workflow. See the paper for dataset construction and experimental details. Run commands from the repository root after following the [installation instructions](../README.md#installation).

## Data preparation

1. Collect videos and aligned point tracks. Split by source video or scene before constructing training clips so that training and evaluation remain separate.
2. Export each clip as a WebDataset sample with a unique shared filename prefix, such as `clip001.video.mp4` and `clip001.tracks_yx.npy`.
3. Pack samples into `.tar` files under a training directory. The loader discovers tar files recursively; repeat `--tar-base` to combine directories.

Each sample uses the following interface:

| Sample field | Contents |
| :-- | :-- |
| `video.mp4` | Video aligned with the track timesteps |
| `tracks_yx.npy` | Float array `[T, N, 2]`, normalized `(y, x)` coordinates in `[-1, 1]` |
| `logits_visible.npy` | Visibility logits `[T, N]`; the loader applies sigmoid |
| `certainty.npy` | Tracking confidence `[T, N]` |
| `meta.json` | Recommended metadata with the actual sampling rate, e.g. `{"fps": 30}` |

Keep frame timing, point identities and spatial coordinates consistent across fields. Supply enough frames and valid tracks for the configured `num_steps` and `num_tracks`. The loader handles sampling, cropping, coordinate conversion and visibility filtering. Motion-prior supervision is derived from the training video; no separately exported prior map is required. The interface is implemented in [`mpc/data.py`](../mpc/data.py).

## Training

```bash
python train.py --config configs/mpc_main.json mpc \
  --tar-base /path/to/training_data \
  --out-dir outputs/mpc
```

Training jointly optimizes trajectory forecasting and motion-prior supervision. The preset supplies model and optimization settings; explicit CLI options override those defaults. Use `configs/baseline.json` to train the baseline with the same data interface. Multi-GPU commands are provided in the [README](../README.md#training).

Each run saves its effective `config.json` and checkpoints. Keep them together: evaluation reads the configuration from the run directory above `checkpoints/`. To resume model, optimizer and scheduler state, use the same configuration and data and add `--load-checkpoint /path/to/run/checkpoints/checkpoint.pt`.

For an initial execution check, add `--max-steps 2 --checkpoint-freq 1` and use a fresh output directory. Check for finite losses and saved state before starting a full run. This short run checks execution, not model quality. List available options with `python train.py mpc --help`.

## Evaluation data

Benchmark evaluation uses dataset annotations, videos and cached TAPNext tracks. Each dataset root must contain `annotations.json`, videos at the paths expected by its loader, and `tapnext/<video_stem>_tapnext.npz` caches. Supported dataset names are `owm`, `physion` and `physics-iq`; Physion uses the `mp4s-redyellow` variant.

To add a dataset, adapt the dataset loader and dispatch in [`mpc/evaluation.py`](../mpc/evaluation.py), preserving the annotation, coordinate and timing conventions consumed by the shared scoring functions. Training tar shards are a separate interface. For an image and two observed point positions without benchmark annotations, use [`predict.py`](../predict.py) as described in the [README](../README.md#predict-your-own-motion).

## Testing and scoring

```bash
python evaluate.py \
  --data-root /path/to/owm --dataset-name owm \
  --ckpt-path checkpoints/mpc/checkpoints/checkpoint.pt \
  --out-path outputs/eval_owm \
  --ensemble-size 5 --ensemble-batch-size 5 \
  --flow-taylor-order 1 --max-eval-samples 1
```

Remove `--max-eval-samples 1` for the full dataset. Evaluation conditions on observed motion, samples future trajectories and compares them with annotated tracks. MPC and the baseline use the same evaluation path; change the checkpoint and its matching configuration to compare models.

Best-5 selects the lowest trajectory MSE among five candidates for each video, then averages over videos. The benchmark scores 32 frames, including observed positions, in normalized `[-1, 1]` coordinates. Add `--best-of-minutes 5` for timed sampling; hardware affects the number of candidates. Keep the data, sampling budget and scoring settings consistent across comparisons. Read the final complete result snapshot; intermediate snapshots are cumulative.

## Environment and validation

The tested environment uses Python 3.11, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124 and transformers 5.8.1. Full execution requires CUDA, DINOv3 model access or a populated cache, and `ffmpeg`.

```bash
python -m compileall -q mpc train.py evaluate.py predict.py
python -m unittest discover -s tests -v
```

Local checks passed compilation, 12 tests, checkpoint loading, single-sample evaluation on all three datasets, custom prediction, and short training/resume runs. Full-dataset scores, multi-GPU training and baseline-weight evaluation were not rerun for this release. README reference scores come from archived evaluations; consult its data-overlap note when interpreting them.
