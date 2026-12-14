from __future__ import annotations

import gc
import click
import einops
import torch
import random
import numpy as np
import pandas as pd
import mediapy as mp
import traceback
import time

from datetime import datetime
from pathlib import Path
from functools import partial
from tqdm import trange

from .checkpoint import get_model
from .model import MyriadStepByStep

DEVICE = "cuda"
MYRIAD_DTYPE = torch.float32
DTYPE = torch.bfloat16





def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def free_mem():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()





def topk_mse(preds: torch.Tensor, target: torch.Tensor, k: int = 5):

    assert preds.ndim == 5 and target.ndim == 4
    B, E, T, N, C = preds.shape
    assert target.shape == (B, T, N, C) and C == 2

    diff = preds - target[:, None, ...]
    se = (diff ** 2).sum(dim=-1)
    denom = torch.tensor(T * N, dtype=se.dtype, device=se.device).view(1, 1).expand(B, 1)

    mse = se.sum(dim=(-1, -2)) / denom

    topk_vals_neg, topk_idx = torch.topk(-mse, k=min(k, E), dim=1)
    topk_vals = - topk_vals_neg

    return mse, topk_vals, topk_idx





@torch.no_grad()
def myriad_predict_function_with_past_cond(
    row,
    model: MyriadStepByStep,
    ensemble_size,
    gt_tracks,
    traj_kind,
    dt_scaling_factor,
    context_length=1,
    ensemble_batch_size: int | None = None,
    **kwargs,
):
    assert context_length == 1, f"Should eval with single-timestep poke conditioning, but found {context_length=}"
    if ensemble_batch_size is None:
        ensemble_batch_size = ensemble_size
    gt_tracks = gt_tracks[traj_kind]["tracks"]
    num_trajectories = gt_tracks.shape[1]
    start_frame = row["start_frame"] - 1
    timesteps = row["context_end"] - start_frame
    total_video_length = row["frames"].shape[0]
    fps = row["fps"]

    gt_tracks_tensor = torch.from_numpy(gt_tracks[..., [1, 0]]).to(DEVICE).to(MYRIAD_DTYPE) / 2 + 0.5
    gt_tracks_before_start = gt_tracks_tensor[:start_frame, ...]
    gt_tracks_for_poke_conditioning = gt_tracks_tensor[start_frame:start_frame+2]
    assert gt_tracks_for_poke_conditioning.shape == (2, num_trajectories, 2), f"{gt_tracks_for_poke_conditioning.shape=}"

    flow_single = (gt_tracks_for_poke_conditioning[1] - gt_tracks_for_poke_conditioning[0])
    pts = torch.stack([gt_tracks_for_poke_conditioning[0], gt_tracks_for_poke_conditioning[0] + flow_single], dim=0).unsqueeze(0).to(DEVICE)
    assert pts.shape == (1, 2, num_trajectories, 2), f"expected {(1, 2, num_trajectories, 2)}, got {pts.shape=}"
    pts = einops.rearrange(pts, "b t n c -> b (t n) c")

    img = einops.rearrange(prepare_frames_for_tapnext(row["frames"][start_frame], dtype=MYRIAD_DTYPE), "h w c -> 1 c h w")

    bf16 = kwargs.get("bf16", False)
    autocast_dtype = torch.bfloat16 if bf16 else torch.float32
    autocast_device = "cuda" if torch.cuda.is_available() else "cpu"
    flow_taylor_order = int(kwargs.get("flow_taylor_order", 1))

    simulation_batches = []
    for batch_start in range(0, ensemble_size, ensemble_batch_size):
        current_ensemble_size = min(ensemble_batch_size, ensemble_size - batch_start)
        if current_ensemble_size > 1:
            pts_batch = einops.repeat(pts, "b ... -> (b e) ...", e=current_ensemble_size)
            img_batch = einops.repeat(img, "b ... -> (b e) ...", e=current_ensemble_size)
        else:
            pts_batch = pts
            img_batch = img

        ts = einops.repeat(torch.arange(timesteps, device=DEVICE).float(), "t -> b t", b=pts_batch.size(0)).to(DEVICE)
        ts = ts * (1 / fps)
        ts = ts * dt_scaling_factor

        camera_static = torch.ones((pts_batch.size(0),), device=DEVICE, dtype=torch.bool)
        with torch.autocast(device_type=autocast_device, dtype=autocast_dtype):
            d_img = {
                k: v.clone() if isinstance(v, torch.Tensor) else v
                for k, v in model.embed_image(img_batch).items()
            }
            simulation = model.predict_simulate(
                n_traj=num_trajectories,
                ts=ts,
                given_pos=pts_batch,
                camera_static=camera_static,
                d_img=d_img,
                verbose=False,
                d_steps=kwargs.get("d_steps", None),
                flow_taylor_order=flow_taylor_order,
            )

        assert simulation.shape == (current_ensemble_size, timesteps, num_trajectories, 2), (
            f"Expected {(current_ensemble_size, timesteps, num_trajectories, 2)}, got {simulation.shape=}"
        )
        gt_tracks_before_start_batch = einops.repeat(
            gt_tracks_before_start,
            "t n c -> e t n c",
            e=current_ensemble_size,
        )
        simulation = torch.cat([gt_tracks_before_start_batch, simulation], dim=1)
        assert simulation[0].shape == gt_tracks_tensor.shape, f"{simulation[0].shape=} {gt_tracks_tensor.shape=}"
        assert simulation.shape == (current_ensemble_size, total_video_length, num_trajectories, 2), (
            f"Expected {(current_ensemble_size, total_video_length, num_trajectories, 2)}, got {simulation.shape=}"
        )
        simulation_batches.append(simulation.detach().cpu())
        del pts_batch, img_batch, ts, camera_static, d_img, simulation, gt_tracks_before_start_batch
        free_mem()

    simulation = torch.cat(simulation_batches, dim=0)
    assert simulation.shape == (ensemble_size, total_video_length, num_trajectories, 2), f"Expected {(ensemble_size, total_video_length, num_trajectories, 2)}, got {simulation.shape=}"

    simulation = simulation * 2 - 1

    return simulation.unsqueeze(0).numpy()[..., [1, 0]], None, []


def myriad_predict_function_with_time_budget(
    *,
    row,
    model: MyriadStepByStep,
    min_ensemble_size: int,
    ensemble_batch_size: int,
    time_budget_sec: float,
    gt_tracks,
    traj_kind,
    dt_scaling_factor,
    context_length=1,
    **kwargs,
):
    if time_budget_sec <= 0:
        raise ValueError(f"time_budget_sec must be positive, got {time_budget_sec}")

    start_time = time.monotonic()
    deadline = start_time + time_budget_sec
    pred_batches = []
    total_ensemble = 0

    while total_ensemble < min_ensemble_size or time.monotonic() < deadline:
        pred_sim, _, query_splits = myriad_predict_function_with_past_cond(
            row=row,
            model=model,
            ensemble_size=ensemble_batch_size,
            ensemble_batch_size=ensemble_batch_size,
            gt_tracks=gt_tracks,
            traj_kind=traj_kind,
            dt_scaling_factor=dt_scaling_factor,
            context_length=context_length,
            **kwargs,
        )
        pred_batches.append(pred_sim)
        total_ensemble += pred_sim.shape[1]
        elapsed = time.monotonic() - start_time
        click.echo(
            f"best-of-time sampling: generated {total_ensemble} trajectories in {elapsed:.1f}s "
            f"(budget={time_budget_sec:.1f}s)"
        )

    pred_sim = np.concatenate(pred_batches, axis=1)
    elapsed = time.monotonic() - start_time
    return pred_sim, None, query_splits, total_ensemble, elapsed





def load_idx_physion(data_root: Path, idx: int, labels: pd.DataFrame, context_frames: int = 16, video_length: int = 150):
    video_name = labels.iloc[idx]['name'].replace("_img", "")

    if 'contain' in video_name:
        task = 'Contain'
    elif 'collision' in video_name:
        task = 'Collide'
    elif 'dominoes' in video_name:
        task = 'Dominoes'
    elif 'drop' in video_name:
        task = "Drop"
    elif 'linking' in video_name:
        task = "Link"
    elif "rolling" in video_name:
        task = "Roll"
    elif "towers" in video_name:
        task = "Support"
    else:
        raise ValueError(f"Unknown task: {video_name}")

    ry_video_name = video_name.split("_")
    ry_video_name.insert(-1, "redyellow")
    ry_video_name = "_".join(ry_video_name) + "_img.mp4"
    ry_video_name = ry_video_name.replace("_redyellow", "-redyellow")

    video_path = data_root / task / "mp4s-redyellow" / ry_video_name
    frames = mp.read_video(str(video_path))

    video_base = Path(video_path).parent.parent

    map_path = video_base / "maps" / f"{video_name}_map.png"
    map_img = mp.read_image(map_path)

    label = labels.iloc[idx]["ground truth outcome"]
    start_frame = labels.iloc[idx]["start_frame"]
    map_vid = map_img[None].repeat(frames.shape[0], axis=0)

    (
        [frames_reduced_fps, map_vid_reduced_fps],
        start_frame,
        context_start,
        context_end
    ) = reduce_fps_cut_and_recalculate_start([frames, map_vid], start_frame, start_frame+video_length, context_frames, factor=2)

    return {

        "map_vid": map_vid_reduced_fps,
        "label": label,


        "frames": frames_reduced_fps,
        "context_start": context_start,
        "start_frame": start_frame,
        "context_end": context_end,
        "video_path": video_path,
        "points": np.array(labels.iloc[idx]["points"]),
        "fps": 15,
    }


def load_idx_physics_iq(data_root: Path, idx: int, labels: pd.DataFrame, context_frames: int = 8, video_length: int = 80):
    conditioning_frames = mp.read_video(data_root / "physics-IQ-benchmark" / labels.iloc[idx]["conditioning_path"])
    testing_frames = mp.read_video(data_root / "physics-IQ-benchmark" / labels.iloc[idx]["testing_path"])
    start_frame = labels.iloc[idx]["start_frame"]

    H, W = conditioning_frames.shape[1:3]
    to_consider = min(H, W)
    scale = 512 / to_consider
    new_H, new_W = int(round(H * scale)), int(round(W * scale))
    conditioning_frames, testing_frames = mp.resize_video(conditioning_frames, (new_H, new_W)), mp.resize_video(testing_frames, (new_H, new_W))

    combined_frames = np.concatenate([conditioning_frames, testing_frames], axis=0)

    (
        [frames_reduced_fps],
        start_frame,
        context_start,
        context_end
    ) = reduce_fps_cut_and_recalculate_start([combined_frames], start_frame, start_frame+video_length, context_frames, factor=1)

    return {
        "frames": frames_reduced_fps,
        "context_start": context_start,
        "start_frame": start_frame,
        "context_end": context_end,
        "video_path": data_root / "physics-IQ-benchmark" / Path(labels.iloc[idx]["conditioning_path"]),
        "points": np.array(labels.iloc[idx]["points"]),
        "fps": 16,
    }


def load_idx_owm(data_root: Path, idx: int, labels: pd.DataFrame, context_frames: int = 8, video_length: int = 80):
    start_frame = labels.iloc[idx]["startFrame"]
    frames = mp.read_video(data_root / "video" / labels.iloc[idx]["name"])

    (
        [frames_reduced_fps],
        start_frame,
        context_start,
        context_end
    ) = reduce_fps_cut_and_recalculate_start([frames], start_frame, start_frame+video_length, context_frames, factor=1)

    return {
        "_eval_source_idx": int(labels.iloc[idx].get("_eval_source_idx", idx)),
        "frames": frames_reduced_fps,
        "context_start": context_start,
        "start_frame": start_frame,
        "context_end": context_end,
        "video_path": Path(labels.iloc[idx]["name"]),
        "points": np.array(labels.iloc[idx]["points"]),
        "fps": frames.metadata.fps,
    }





def get_extra_query_pts_default(
    row,
    **kwargs,
):
    H, W = row["frames"].shape[1:3]
    grid = torch.rand((kwargs["num_random"], 2))
    grid = grid.mul(torch.tensor([W, H])[None, :])
    return {
        "random": grid.detach().cpu().numpy(),
    }


def reduce_fps_cut_and_recalculate_start(videos, start_frame, end_frame, context, factor=2):
    assert all(v.shape[0] == videos[0].shape[0] for v in videos), "All videos must have the same number of frames"

    context_start = max(0, start_frame - context)
    context_end = min(videos[0].shape[0], end_frame)

    videos = [v[context_start:context_end:factor] for v in videos]
    start_frame = (start_frame - context_start) // factor
    context_start = 0
    context_end = len(videos[0])

    return videos, start_frame, context_start, context_end


def prepare_frames_for_tapnext(frames, *, device=DEVICE, dtype=DTYPE):
    if isinstance(frames, torch.Tensor):
        return (frames / 255.0 * 2 - 1).to(device).to(dtype)
    elif isinstance(frames, np.ndarray):
        return torch.from_numpy(frames.astype(np.float32) / 255.0 * 2 - 1).to(device).to(dtype)


def prepare_points_for_tapnext(points):
    return points[..., [1, 0]]


def pin_xy_to_norm(points, *, W, H):
    return points / np.array([[W, H]])


def all_extra_query_points_except(query_points, *, keys: list[str], return_keys=False):
    if return_keys:
        return {k: query_points[k] for k in query_points if k not in keys}
    return [query_points[k] for k in query_points if k not in keys]


def resample_generated_to_conditioning(conditioning: np.ndarray, generated: np.ndarray):
    return mp.resize_video(generated, (conditioning.shape[1], conditioning.shape[2]))


def get_tapnext_cache(data_root: Path, video_path: Path):
    cache_path = data_root / "tapnext" / (video_path.stem + "_tapnext.npz")
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        return {
            'tracks_yx.npy': data['tracks_yx.npy'],
            'logits_visible.npy': data['logits_visible.npy'],
            'certainty.npy': data['certainty.npy'],
            'query_points.npy': data['query_points.npy'],
            'query_points_splits.npy': data.get('query_points_splits.npy', None),
        }, True

    raise NotImplementedError("No Track annotations available")


def get_annotated_video(*, data_root: Path, row, get_extra_query_pts, override_cache = False, **kwargs):
    frames_tensor = einops.rearrange(prepare_frames_for_tapnext(row["frames"]).unsqueeze(0), "b t h w c -> b c t h w")
    H, W = frames_tensor.shape[3:]
    pin_to_frame_size = partial(pin_xy_to_norm, H=H-1, W=W-1)


    extra_query_points = get_extra_query_pts(row, **kwargs)
    extra_queries = [prepare_points_for_tapnext(pin_to_frame_size(x)) for x in all_extra_query_points_except(extra_query_points, keys=["random", "all"])]
    query_type_lens = [kwargs["num_bg"], *[x.shape[0] for x in extra_queries]]
    split_idxs = np.cumsum(query_type_lens)

    tapnext_dict, _ = get_tapnext_cache(
        data_root=data_root,
        video_path=row["video_path"],
    )

    tracks = tapnext_dict['tracks_yx.npy'][0]
    visibility = np.ones_like(tapnext_dict['logits_visible.npy'][0])
    certainty = np.ones_like(tapnext_dict['certainty.npy'][0])

    split_tracks = np.split(tracks, split_idxs, axis=1)
    split_visibilty = np.split(visibility, split_idxs, axis=1)
    split_certainty = np.split(certainty, split_idxs, axis=1)


    all_annotations = {
        "all": {
            "tracks": tracks,
            "visibility": visibility,
            "certainty": certainty,
        },
        "background": {
            "tracks": split_tracks[0],
            "visibility": split_visibilty[0],
            "certainty": split_certainty[0],
            "index": 0,
        },
        "annotated": {
            "tracks": split_tracks[-1],
            "visibility": split_visibilty[-1],
            "certainty": split_certainty[-1],
            "index": -1,
        },
        **{
            k: {
                "tracks": split_tracks[1 + i],
                "visibility": split_visibilty[1 + i],
                "certainty": split_certainty[1 + i],
                "index": 1 + i,
            }
            for i, k in enumerate(all_extra_query_points_except(extra_query_points, keys=["random", "all"], return_keys=True))
        }
    }
    return all_annotations, torch.from_numpy(tapnext_dict['query_points.npy']).to(DEVICE), tapnext_dict['query_points_splits.npy']


def evaluate_for_idx_generic(row, annotations, pred_sim, query_splits, cut_video_to_len):
    start_frame = row["start_frame"] - 1
    if cut_video_to_len is None:
        end_frame = pred_sim.shape[2]
    else:
        end_frame = start_frame + cut_video_to_len

    pred_sim = pred_sim[:, :, start_frame:end_frame, ...]
    pred_sim_split = np.split(pred_sim, query_splits, axis=-2)
    pred_annotated = torch.from_numpy(pred_sim_split[-1])

    gt_annotated = torch.from_numpy(annotations["annotated"]["tracks"]).unsqueeze(0)
    gt_annotated = gt_annotated[:, start_frame:end_frame, ...]

    mse, top_k_mse_vals, top_k_mse_idx = topk_mse(pred_annotated, gt_annotated)

    return {
        **{f"{i}_MSE": mse[0, i].item() for i in range(mse.shape[1])},
        "top_k_MSE": top_k_mse_vals[0, 0].item(),
    }, top_k_mse_idx


def normalized_yx_to_pixel_xy(tracks_yx: np.ndarray, *, height: int, width: int):
    y = (tracks_yx[..., 0] + 1.0) * 0.5 * (height - 1)
    x = (tracks_yx[..., 1] + 1.0) * 0.5 * (width - 1)
    return np.stack([x, y], axis=-1)


def prediction_annotated_tracks_yx(pred_sim: np.ndarray, query_splits: np.ndarray | None, ensemble_idx: int):
    if pred_sim.ndim != 5 or pred_sim.shape[0] != 1:
        raise ValueError(f"Expected pred_sim shape (1, E, T, N, 2), got {pred_sim.shape}")
    if ensemble_idx < 0 or ensemble_idx >= pred_sim.shape[1]:
        raise ValueError(f"Ensemble index {ensemble_idx} is out of range for {pred_sim.shape[1]} predictions")

    pred_yx_all = pred_sim[0, ensemble_idx]
    if query_splits is None:
        return pred_yx_all
    return np.split(pred_yx_all, query_splits, axis=-2)[-1]


def save_owm_prediction_figure(
    *,
    row,
    annotations: dict,
    pred_sim: np.ndarray,
    query_splits: np.ndarray,
    idx: int,
    ensemble_idx: int,
    out_dir: Path,
    tag: str,
    horizon: int | None,
    file_format: str = "png",
    draw_gt: bool = True,
    draw_pred: bool = True,
):
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    start_frame = int(row["start_frame"]) - 1
    end_frame = pred_sim.shape[2] if horizon is None else min(pred_sim.shape[2], start_frame + horizon)
    if end_frame <= start_frame:
        raise ValueError(f"Invalid figure window: start_frame={start_frame}, end_frame={end_frame}")

    frame = np.asarray(row["frames"][start_frame])
    height, width = frame.shape[:2]

    pred_yx = prediction_annotated_tracks_yx(pred_sim, query_splits, ensemble_idx)
    pred_xy = normalized_yx_to_pixel_xy(pred_yx[start_frame:end_frame], height=height, width=width)

    gt_yx = annotations["annotated"]["tracks"][start_frame:end_frame]
    gt_xy = normalized_yx_to_pixel_xy(gt_yx, height=height, width=width)

    video_stem = Path(row["video_path"]).stem
    sample_dir = out_dir / f"{idx:04d}_{video_stem}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_path = sample_dir / f"{tag}.{file_format}"

    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(frame)

    if draw_gt:
        for n in range(gt_xy.shape[1]):
            pts = gt_xy[:, n]
            valid = np.isfinite(pts).all(axis=-1)
            if valid.sum() >= 2:
                ax.plot(pts[valid, 0], pts[valid, 1], color="lime", linewidth=4.0, alpha=0.95)

        if gt_xy.shape[0] > 0:
            ax.scatter(
                gt_xy[0, :, 0],
                gt_xy[0, :, 1],
                s=70,
                color="black",
                edgecolors="lime",
                linewidths=1.2,
                alpha=0.95,
            )

    if draw_pred:
        for n in range(pred_xy.shape[1]):
            pts = pred_xy[:, n]
            valid = np.isfinite(pts).all(axis=-1)
            if valid.sum() >= 2:
                ax.plot(pts[valid, 0], pts[valid, 1], color="lime", linewidth=4.0, alpha=0.95)

        if pred_xy.shape[0] > 0:
            ax.scatter(
                pred_xy[0, :, 0],
                pred_xy[0, :, 1],
                s=70,
                color="black",
                edgecolors="lime",
                linewidths=1.2,
                alpha=0.95,
            )

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return out_path


def save_owm_prediction_figures(
    *,
    row,
    annotations: dict,
    pred_sim: np.ndarray,
    query_splits: np.ndarray,
    idx: int,
    out_dir: Path,
    file_format: str,
    figure_mode: str = "overlay",
):
    _, best_32_idx = evaluate_for_idx_generic(row, annotations, pred_sim, query_splits, cut_video_to_len=32)
    best_32 = int(best_32_idx[0, 0].item())

    if figure_mode == "overlay":
        _, best_full_idx = evaluate_for_idx_generic(row, annotations, pred_sim, query_splits, cut_video_to_len=None)
        best_full = int(best_full_idx[0, 0].item())
        return {
            "best_mse_32": save_owm_prediction_figure(
                row=row,
                annotations=annotations,
                pred_sim=pred_sim,
                query_splits=query_splits,
                idx=idx,
                ensemble_idx=best_32,
                out_dir=out_dir,
                tag="best_mse_32_overlay",
                horizon=32,
                file_format=file_format,
            ),
            "best_mse_full": save_owm_prediction_figure(
                row=row,
                annotations=annotations,
                pred_sim=pred_sim,
                query_splits=query_splits,
                idx=idx,
                ensemble_idx=best_full,
                out_dir=out_dir,
                tag="best_mse_full_overlay",
                horizon=None,
                file_format=file_format,
            ),
        }
    if figure_mode != "separate":
        raise ValueError(f"Unknown prediction figure mode: {figure_mode}")

    return {
        "best_mse_32_prediction": save_owm_prediction_figure(
            row=row,
            annotations=annotations,
            pred_sim=pred_sim,
            query_splits=query_splits,
            idx=idx,
            ensemble_idx=best_32,
            out_dir=out_dir,
            tag="best_mse_32_prediction",
            horizon=32,
            file_format=file_format,
            draw_gt=False,
            draw_pred=True,
        ),
        "gt_32": save_owm_prediction_figure(
            row=row,
            annotations=annotations,
            pred_sim=pred_sim,
            query_splits=query_splits,
            idx=idx,
            ensemble_idx=best_32,
            out_dir=out_dir,
            tag="gt_32",
            horizon=32,
            file_format=file_format,
            draw_gt=True,
            draw_pred=False,
        ),
    }





def benchmark(
    *,
    data_root: str,
    dataset_name: str,
    model,
    ensemble_size: int = 5,
    ensemble_batch_size: int | None = None,
    get_annotation_fn_kwargs: dict,
    pred_fn_kwargs: dict,
    out_path: Path,
    cut_video_to_len: int | None = None,
    save_owm_figures: bool = False,
    owm_figure_out_dir: Path | None = None,
    owm_figure_format: str = "png",
    max_eval_samples: int | None = None,
    eval_idx: int | None = None,
    eval_indices: tuple[int, ...] | None = None,
    best_of_minutes: float | None = None,
    prediction_figure_mode: str = "overlay",
):
    if save_owm_figures and dataset_name not in {"owm", "physion", "physics-iq"}:
        raise ValueError("Prediction figure visualization is currently supported for owm, physion, and physics-iq")

    if dataset_name == "owm":
        load_idx_fn = load_idx_owm
    elif dataset_name == "physion":
        load_idx_fn = load_idx_physion
    elif dataset_name == "physics-iq":
        load_idx_fn = load_idx_physics_iq
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    labels = pd.read_json(Path(data_root) / "annotations.json")
    labels["_eval_source_idx"] = np.arange(len(labels))
    if eval_indices is not None:
        labels = labels.iloc[list(eval_indices)].reset_index(drop=True)
    elif eval_idx is not None:
        labels = labels.iloc[[eval_idx]].reset_index(drop=True)
    if max_eval_samples is not None:
        labels = labels.iloc[:max_eval_samples].reset_index(drop=True)

    metrics = []
    out_path = out_path / "partial_results"
    out_path.mkdir(parents=True, exist_ok=True)
    if save_owm_figures:
        owm_figure_out_dir = Path(owm_figure_out_dir)
        owm_figure_out_dir.mkdir(parents=True, exist_ok=True)
        click.echo(f"Saving prediction figures to {owm_figure_out_dir}")

    for idx in trange(len(labels)):
        try:
            row = load_idx_fn(data_root=data_root, idx=idx, labels=labels)
            source_idx = int(row.get("_eval_source_idx", idx))

            seed_everything(42)
            annotations, _, query_splits = get_annotated_video(
                data_root=data_root,
                row=row,
                get_extra_query_pts=get_extra_query_pts_default,
                **get_annotation_fn_kwargs,
            )

            seed_everything(42)
            pred_kwargs = {
                **pred_fn_kwargs,
                "sample_tag": f"{source_idx:04d}_{Path(row['video_path']).stem}",
            }
            actual_ensemble_size = ensemble_size
            best_of_elapsed_sec = None
            if best_of_minutes is None:
                pred_sim, _, query_splits = myriad_predict_function_with_past_cond(
                    row=row,
                    model=model,
                    ensemble_size=ensemble_size,
                    ensemble_batch_size=ensemble_batch_size,
                    gt_tracks=annotations,
                    **pred_kwargs,
                )
            else:
                pred_sim, _, query_splits, actual_ensemble_size, best_of_elapsed_sec = myriad_predict_function_with_time_budget(
                    row=row,
                    model=model,
                    min_ensemble_size=ensemble_size,
                    ensemble_batch_size=ensemble_batch_size,
                    time_budget_sec=best_of_minutes * 60.0,
                    gt_tracks=annotations,
                    **pred_kwargs,
                )


            generic_metrics, _ = evaluate_for_idx_generic(row, annotations, pred_sim, query_splits, cut_video_to_len)

            figure_paths = {}
            if save_owm_figures:
                figure_paths = save_owm_prediction_figures(
                    row=row,
                    annotations=annotations,
                    pred_sim=pred_sim,
                    query_splits=query_splits,
                    idx=source_idx,
                    out_dir=owm_figure_out_dir,
                    file_format=owm_figure_format,
                    figure_mode=prediction_figure_mode,
                )

            row_metrics = {
                **generic_metrics,
                "idx": source_idx,
                "eval_order": idx,
                "flow_taylor_order": int(pred_kwargs.get("flow_taylor_order", 1)),
                "actual_ensemble_size": int(actual_ensemble_size),
            }
            if best_of_minutes is not None:
                row_metrics["best_of_minutes"] = float(best_of_minutes)
                row_metrics["best_of_elapsed_sec"] = float(best_of_elapsed_sec)
            if figure_paths:
                row_metrics["prediction_figures_dir"] = str(next(iter(figure_paths.values())).parent)
                for key, path in figure_paths.items():
                    row_metrics[f"prediction_figure_{key}"] = str(path)
            metrics.append(row_metrics)
            pd.DataFrame([metrics]).to_json(out_path / f"{source_idx:04d}.json", orient="records", indent=4)
        except Exception as e:
            print(f"Error processing index {idx}: {e}")
            traceback.print_exc()
            raise RuntimeError(f"Evaluation failed at sample {idx}; refusing a partial benchmark score.") from e

    return metrics


@click.command(context_settings={"show_default": True})
@click.option("--data-root", required=True, type=click.Path(dir_okay=True, file_okay=False, path_type=Path))
@click.option("--ckpt-path", required=True, type=click.Path(dir_okay=False, file_okay=True, path_type=Path))
@click.option("--dataset-name", type=str, required=True, help="Dataset name we want to use.")
@click.option("--out-path", type=click.Path(dir_okay=True, file_okay=False, path_type=Path), default="./eval_results")
@click.option("--ensemble-size", default=5, show_default=True, type=int)
@click.option(
    "--best-of-minutes",
    default=None,
    show_default=True,
    type=float,
    help=(
        "If set, evaluate oracle-best over all trajectories generated within this many minutes per sample. "
        "--ensemble-size becomes the minimum number of trajectories."
    ),
)
@click.option("--max-eval-samples", default=None, show_default=True, type=int, help="Only evaluate the first N dataset samples.")
@click.option("--eval-idx", default=None, type=int, help="Only evaluate one dataset sample by annotation index.")
@click.option("--eval-indices", default=None, type=str, help="Comma-separated annotation indices to evaluate.")
@click.option(
    "--ensemble-batch-size",
    default=None,
    show_default=True,
    type=int,
    help="Number of ensemble samples to run per GPU batch. Defaults to --ensemble-size.",
)
@click.option(
    "--save-owm-figures",
    "--save-prediction-figures",
    "save_owm_figures",
    is_flag=True,
    help="Save paper-style static prediction/GT overlay figures for OWM or Physics-IQ.",
)
@click.option(
    "--owm-figure-out-dir",
    "--prediction-figure-out-dir",
    "owm_figure_out_dir",
    type=click.Path(dir_okay=True, file_okay=False, path_type=Path),
    default="outputs/figures",
    show_default=True,
    help="Directory for static prediction/GT overlay figures.",
)
@click.option(
    "--owm-figure-format",
    "--prediction-figure-format",
    "owm_figure_format",
    type=click.Choice(["png", "pdf"]),
    default="png",
    show_default=True,
    help="File format for static overlay figures.",
)
@click.option(
    "--prediction-figure-mode",
    type=click.Choice(["overlay", "separate"]),
    default="overlay",
    show_default=True,
    help="overlay saves prediction and GT together; separate saves prediction-only and GT-only figures.",
)
@click.option(
    "--flow-taylor-order",
    default=1,
    show_default=True,
    type=int,
    help="Order of the finite-difference Taylor flow expression used for historical flow tokens.",
)
def main(
    data_root: Path,
    ckpt_path: Path,
    dataset_name: str,
    out_path: Path,
    ensemble_size: int,
    best_of_minutes: float | None,
    max_eval_samples: int | None,
    eval_idx: int | None,
    eval_indices: str | None,
    ensemble_batch_size: int | None,
    save_owm_figures: bool,
    owm_figure_out_dir: Path,
    owm_figure_format: str,
    prediction_figure_mode: str,
    flow_taylor_order: int,
):
    seed_everything(42)
    out_path = Path(out_path) / dataset_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path.mkdir(parents=True, exist_ok=True)

    model = get_model("openset", ckpt_path, compile_mode="none").to(MYRIAD_DTYPE)

    free_mem()
    if ensemble_batch_size is None:
        ensemble_batch_size = ensemble_size
    parsed_eval_indices = None
    if eval_indices:
        parsed_eval_indices = tuple(int(x.strip()) for x in eval_indices.split(",") if x.strip())
        if len(parsed_eval_indices) == 0:
            raise click.UsageError("--eval-indices was provided but no valid integer indices were found.")
    metrics = benchmark(
        data_root = data_root,
        dataset_name = dataset_name,
        model = model,
        ensemble_size = ensemble_size,
        ensemble_batch_size = ensemble_batch_size,
        max_eval_samples = max_eval_samples,
        eval_idx = eval_idx,
        eval_indices = parsed_eval_indices,
        best_of_minutes = best_of_minutes,
        get_annotation_fn_kwargs=dict(
            num_bg = 10,
            num_random = 1024,
            jitter_scale = 3.5,
        ),
        pred_fn_kwargs=dict(
            traj_kind="annotated",
            dt_scaling_factor=30,
            flow_taylor_order=flow_taylor_order,
        ),
        out_path = out_path,
        cut_video_to_len = 32,
        save_owm_figures = save_owm_figures,
        owm_figure_out_dir = owm_figure_out_dir,
        owm_figure_format = owm_figure_format,
        prediction_figure_mode = prediction_figure_mode,
    )

    metrics_df = pd.DataFrame(metrics)
    if len(metrics_df) == 0:
        raise RuntimeError("No samples were evaluated successfully. See the per-index traceback above for the root cause.")
    tk = metrics_df["top_k_MSE"]
    click.echo("\n\n Benchmark Results:")
    click.echo(f"top_k_MSE: {tk.mean():.6f}")
    if "actual_ensemble_size" in metrics_df:
        actual_e = metrics_df["actual_ensemble_size"]
        click.echo(
            "actual_ensemble_size: "
            f"mean={actual_e.mean():.2f}, min={int(actual_e.min())}, max={int(actual_e.max())}"
        )


def run():

    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 4096
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        torch._dynamo.config.accumulated_recompile_limit = 4096
    torch.set_grad_enabled(False)
    torch._dynamo.config.cache_size_limit = max(2**15, torch._dynamo.config.cache_size_limit)
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        torch._dynamo.config.accumulated_recompile_limit = max(2**15, torch._dynamo.config.accumulated_recompile_limit)

    from einops._torch_specific import allow_ops_in_compiled_graph

    allow_ops_in_compiled_graph()

    main()
    click.echo("Done! 🥳")


if __name__ == "__main__":
    run()
