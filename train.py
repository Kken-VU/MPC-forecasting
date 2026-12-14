import os
import json
import math
from pathlib import Path
import logging
import random
from datetime import datetime
from functools import partial

import click
import torch
import torch.distributed as dist
import torch.distributed.nn as dist_nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.attention.flex_attention import create_block_mask
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LambdaLR, SequentialLR
import numpy as np
from tqdm.auto import tqdm
from einops import rearrange, repeat


def endless_iter(iterable):
    while True:
        yield from iterable


def make_scheduler(optimizer, lr, warmup_steps, max_steps, scheduler_type="linear"):

    has_warmup = warmup_steps > 0
    has_decay = max_steps is not None

    if scheduler_type == "cosine":
        if has_warmup and has_decay:
            warmup = LinearLR(optimizer, start_factor=1e-8 / lr, end_factor=1.0, total_iters=warmup_steps)
            decay = CosineAnnealingLR(optimizer, T_max=max(1, max_steps - warmup_steps), eta_min=1e-8)
            return SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warmup_steps])
        elif has_warmup:
            return LinearLR(optimizer, start_factor=1e-8 / lr, end_factor=1.0, total_iters=warmup_steps)
        elif has_decay:
            return CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=1e-8)
        else:
            return LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    else:
        if has_warmup and has_decay:
            warmup = LinearLR(optimizer, start_factor=1e-8 / lr, end_factor=1.0, total_iters=warmup_steps)
            decay = LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=max(1, max_steps - warmup_steps))
            return SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warmup_steps])
        elif has_warmup:
            return LinearLR(optimizer, start_factor=1e-8 / lr, end_factor=1.0, total_iters=warmup_steps)
        elif has_decay:
            return LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=max_steps)
        else:
            return LambdaLR(optimizer, lr_lambda=lambda _: 1.0)










def myriad_make_train_fns(
    model,
    real_model,
    device,
    device_type,
    is_distributed,
    use_learned_taylor_confidence=False,
    use_dense_taylor_confidence=False,
    taylor_gate_eps=0.1,
    taylor_conf_dropout=0.0,
    taylor_conf_loss_weight=0.1,
    taylor_dense_high_weight_alpha=0.0,
    taylor_integration_mode="scalar_gate",
    taylor_injection_location="pre_query",
    taylor_prior_query_strategy="constant",
    taylor_prior_control="spatial",
):

    from mpc.model import query_causal_mask_mod as myriad_mask_mod

    def init_caches(batch):
        B = batch["pos_poke"].size(0)
        L_poke = batch["pos_poke"].size(1)
        L_query = batch["pos_query"].size(1)
        assert L_query == L_poke, f"Expected L_query == L_poke, got {L_query} vs {L_poke}"

        d_img = real_model.embed_image(batch["x"].to(device))
        L_prefix = d_img["L"]
        block_mask = create_block_mask(
            myriad_mask_mod(l_prefix=L_prefix, l_seq=L_poke, n_query=1),
            B=1, H=1,
            Q_LEN=L_prefix + L_poke + L_query,
            KV_LEN=L_prefix + L_poke + L_query,
            device=device,
        )
        is_query = repeat(
            torch.cat([
                torch.zeros(L_poke, dtype=torch.bool, device=device),
                torch.ones(L_query, dtype=torch.bool, device=device),
            ]),
            "l -> b l", b=B,
        )
        return block_mask, is_query, L_poke

    def compute_step(batch, block_mask, is_query, L_poke, compute_metrics=False, flow_mask=None):
        pos_poke, pos_query = batch["pos_poke"], batch["pos_query"]
        if pos_query.ndim > pos_poke.ndim:
            pos_query = rearrange(pos_query, "b n_p n_q ... -> b (n_p n_q) ...")
        pos = torch.cat([pos_poke, pos_query], dim=1)

        pos_orig = (
            torch.cat([batch["pos_orig_poke"], batch["pos_orig_query"]], dim=1)
            if "pos_orig_poke" in batch and "pos_orig_query" in batch else None
        )
        t = (
            torch.cat([batch["t_poke"], batch["t_query"]], dim=1)
            if "t_poke" in batch and "t_query" in batch else None
        )
        track_id = (
            torch.cat([batch["id_poke"], batch["id_query"]], dim=1)
            if "id_poke" in batch and "id_query" in batch else None
        )

        flow_poke, flow_query = batch["flow_poke"], batch["flow_query"]
        if flow_query.ndim > flow_poke.ndim:
            flow_query = rearrange(flow_query, "b n_p n_q ... -> b (n_p n_q) ...")
        flow_target = flow_query
        flow = torch.cat([flow_poke, torch.zeros_like(flow_target)], dim=1)
        taylor_conf = None

        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            d_img = real_model.embed_image(batch["x"])
            taylor_conf_pred = None
            taylor_dense_pred = None
            taylor_dense_target_for_metrics = None
            taylor_dense_motion_mask_for_metrics = None
            loss_conf = flow_target.new_zeros(())
            if use_learned_taylor_confidence:
                if not use_dense_taylor_confidence:
                    raise RuntimeError(
                        "Sparse Taylor confidence was removed. "
                        "Use --use-learned-taylor-confidence with --use-dense-taylor-confidence."
                    )
                if "taylor_dense" not in batch:
                    raise RuntimeError("use_dense_taylor_confidence=True requires batch['taylor_dense'].")
                T_dense = batch["taylor_dense"].shape[1]
                N_tracks = max(1, L_poke // max(1, T_dense))
                if T_dense * N_tracks != L_poke:
                    raise RuntimeError(
                        f"Cannot reshape dense Taylor tokens: {L_poke=} is not divisible by {T_dense=}."
                    )
                pos_poke_only = pos[:, :L_poke].reshape(pos.shape[0], T_dense, N_tracks, pos.shape[-1])
                pos_orig_poke_only = (
                    pos_orig[:, :L_poke].reshape(pos_orig.shape[0], T_dense, N_tracks, pos_orig.shape[-1])
                    if pos_orig is not None else None
                )
                flow_poke_only = flow[:, :L_poke].reshape(flow.shape[0], T_dense, N_tracks, flow.shape[-1])
                t_poke_only = (
                    t[:, :L_poke].reshape(t.shape[0], T_dense, N_tracks)
                    if t is not None else None
                )
                taylor_conf_pred_poke, _, taylor_dense_pred, _ = real_model.predict_taylor_confidence(
                    d_img=d_img,
                    pos=pos_poke_only,
                    pos_orig=pos_orig_poke_only,
                    flow=flow_poke_only,
                    t=t_poke_only,
                    is_query=None,
                    return_dense=True,
                )
                taylor_conf_pred_poke = rearrange(taylor_conf_pred_poke, "b t n c -> b (t n) c")
                taylor_conf_pred_query = torch.ones_like(flow_target[..., :1])
                if taylor_prior_query_strategy != "constant":
                    pos_query_only = pos[:, L_poke:].reshape(pos.shape[0], T_dense, N_tracks, pos.shape[-1])
                    if taylor_prior_query_strategy == "static":
                        if pos_orig is None:
                            raise RuntimeError("taylor_prior_query_strategy='static' requires pos_orig.")
                        sample_pos_query = pos_orig[:, L_poke:].reshape(
                            pos_orig.shape[0], T_dense, N_tracks, pos_orig.shape[-1]
                        )
                    elif taylor_prior_query_strategy == "dynamic":
                        sample_pos_query = pos_query_only
                    else:
                        raise RuntimeError(
                            f"Unhandled taylor_prior_query_strategy={taylor_prior_query_strategy!r}."
                        )
                    if taylor_prior_control == "global":
                        taylor_conf_pred_query = taylor_dense_pred.mean(dim=(-2, -1)).unsqueeze(2).expand(
                            -1, -1, N_tracks, -1
                        )
                    elif taylor_prior_control == "spatial":
                        taylor_conf_pred_query = real_model.taylor_conf_head._sample_dense(
                            taylor_dense_pred,
                            sample_pos_query,
                        )
                    else:
                        raise RuntimeError(f"Unhandled taylor_prior_control={taylor_prior_control!r}.")
                    taylor_conf_pred_query = rearrange(taylor_conf_pred_query, "b t n c -> b (t n) c")
                taylor_conf_pred = torch.cat(
                    [taylor_conf_pred_poke, taylor_conf_pred_query],
                    dim=1,
                )
                if taylor_conf_pred is None:
                    raise RuntimeError(
                        "use_learned_taylor_confidence=True requires model.learned_taylor_confidence=True."
                    )
                taylor_conf = taylor_conf_pred
                if taylor_dense_pred is None or "taylor_dense" not in batch:
                    raise RuntimeError(
                        "use_dense_taylor_confidence=True requires batch['taylor_dense'] "
                        "and a dense Taylor confidence head."
                    )
                dense_target = batch["taylor_dense"].to(device=taylor_dense_pred.device).float()
                dense_target = torch.nn.functional.interpolate(
                    dense_target.reshape(-1, *dense_target.shape[-3:]),
                    size=taylor_dense_pred.shape[-2:],
                    mode="area",
                ).reshape_as(taylor_dense_pred).to(dtype=taylor_dense_pred.dtype)
                taylor_dense_target_for_metrics = dense_target
                pred_dense = taylor_dense_pred.float()
                dense_target_f = dense_target.float()
                err = pred_dense - dense_target_f
                motion_mask = (dense_target_f > 0.0).float()
                high_weight = 1.0 + float(taylor_dense_high_weight_alpha) * dense_target_f
                dense_weight = motion_mask * high_weight
                taylor_dense_motion_mask_for_metrics = motion_mask
                loss_conf = (err.square() * dense_weight).sum() / dense_weight.sum().clamp_min(1.0)
            distribution = model(
                pos=pos, pos_orig=pos_orig, t=t, track_id=track_id,
                flow=flow, is_query=is_query,
                camera_static=batch["camera_static"],
                mask=block_mask, d_img=d_img, track_id_emb_table=None,
                taylor_conf=taylor_conf,
                taylor_gate_eps=taylor_gate_eps,
                taylor_conf_dropout=taylor_conf_dropout,
            )
            loss = distribution[:, L_poke:].loss(flow_target)
            if flow_mask is not None:
                valid = flow_mask.sum()
                loss_flow = (loss * flow_mask).sum() / valid if valid > 0 else loss.new_zeros(())
            else:
                loss_flow = loss.mean()
            loss = loss_flow + float(taylor_conf_loss_weight) * loss_conf

        if not compute_metrics:
            return loss

        with torch.no_grad():
            metrics = {}
            samples = distribution[:, L_poke:].sample()
            epe = (samples - flow_target).norm(dim=-1)
            metrics["loss_flow"] = loss_flow.detach()
            if use_learned_taylor_confidence:
                metrics["loss_taylor_conf"] = loss_conf.detach()
                if taylor_dense_pred is not None:
                    metrics["taylor_dense_pred_mean"] = taylor_dense_pred.mean().detach()
                    metrics["taylor_dense_pred_max"] = taylor_dense_pred.max().detach()
                if taylor_dense_target_for_metrics is not None:
                    metrics["taylor_dense_gt_mean"] = taylor_dense_target_for_metrics.mean().detach()
                    metrics["taylor_dense_gt_max"] = taylor_dense_target_for_metrics.max().detach()
                if taylor_dense_motion_mask_for_metrics is not None:
                    metrics["taylor_dense_motion_frac"] = taylor_dense_motion_mask_for_metrics.mean().detach()
            metrics["epe"] = epe.mean().detach()
            for alpha in [0.1, 0.01, 0.001]:
                metrics[f"pck@{alpha}"] = epe.le(alpha).float().mean().detach()
            metrics["flow_mag_gt"] = flow_target.norm(p=2, dim=-1).mean().detach()
            metrics["flow_mag_pred"] = samples.norm(p=2, dim=-1).mean().detach()
            metrics["frac_static_camera"] = batch["camera_static"].float().mean().detach()

        return loss, metrics

    return init_caches, compute_step






def prepare_training_precision(model):

    from mpc.model import RFHeadDistributionOutput
    if isinstance(model.distribution_head, RFHeadDistributionOutput):
        model.distribution_head.head.to(dtype=torch.bfloat16)


def _train(
    data,
    model_cls,
    make_train_fns,
    out_dir,
    max_steps,
    checkpoint_freq,
    clip_grad_norm,
    compile,
    autotune,
    load_checkpoint,
    ckpt_load_step,
    ckpt_load_optim,
    ckpt_load_scheduler,
    lr,
    weight_decay,
    warmup_steps,
    scheduler_type,
    wandb_enabled,
    wandb_project,
    config_dict,
):

    slurm_id = os.environ.get("SLURM_JOB_ID")
    timestamp = datetime.now().strftime("%H-%M-%S")
    date_str = datetime.now().strftime("%Y-%m-%d")
    run_id = slurm_id if slurm_id is not None else timestamp
    out_path = Path(out_dir) / date_str / run_id
    out_path.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(__name__)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out_path / "train.log"),
        ],
    )


    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1
    if is_distributed:
        dist.init_process_group()
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device_type = "cuda"
        device = torch.device(f"{device_type}:{local_rank}")
        torch.cuda.set_device(device)
        logger.info(f"Running distributed. Local rank: {local_rank}, World size: {world_size}")
        rank0logger = logging.getLogger(__name__)
        if rank != 0:
            rank0logger.disabled = True
        barrier = dist.barrier
    else:
        rank = 0
        device_type = "mps" if torch.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_type)
        logger.info(f"Running non-distributed on {device_type}")
        rank0logger = logger
        barrier = lambda: None


    if rank == 0:
        config_path = out_path / "config.json"
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)
        rank0logger.info(f"Saved config to {config_path}")


    if wandb_enabled and rank == 0:
        import wandb
        wandb.init(
            project=wandb_project,
            config=config_dict | {"global_batch_size": config_dict.get("batch_size", 1) * world_size},
            dir=out_path,
        )


    if load_checkpoint is not None:
        checkpoint = torch.load(load_checkpoint, weights_only=False, map_location=device)
        checkpoint_step = int(checkpoint["step"])
        start_step = checkpoint_step if ckpt_load_step else 0
        rank0logger.info(
            f"Loaded checkpoint from {load_checkpoint} @ step {checkpoint_step}. "
            f"Starting this run at step {start_step}."
        )
    else:
        checkpoint = None
        start_step = 0


    seed = 42 + rank + start_step
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model_cls().to(device)
    real_model = model.module if hasattr(model, "module") else model
    prepare_training_precision(real_model)
    optimizer = AdamW(real_model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = make_scheduler(
        optimizer, lr=lr,
        warmup_steps=warmup_steps, max_steps=max_steps,
        scheduler_type=scheduler_type,
    )

    rank0logger.info(model)
    rank0logger.info(
        f"Total params: {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M"
        f" ({sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M trainable)"
    )


    if load_checkpoint is not None:
        load_status = model.load_state_dict(checkpoint["model"], strict=False)
        has_learned_taylor_head = getattr(real_model, "taylor_conf_head", None) is not None
        allowed_missing = (
            [k for k in load_status.missing_keys if k.startswith("taylor_conf_head.")]
            if has_learned_taylor_head else []
        )
        unexpected = list(load_status.unexpected_keys)
        missing = [k for k in load_status.missing_keys if k not in set(allowed_missing)]
        if missing or unexpected:
            raise RuntimeError(
                "Checkpoint state did not match model. "
                f"Missing keys: {missing}. Unexpected keys: {unexpected}."
            )
        if allowed_missing:
            rank0logger.info(
                "Checkpoint did not contain learned Taylor head weights; "
                "initialized taylor_conf_head from scratch."
            )
        if ckpt_load_optim and allowed_missing:
            rank0logger.info(
                "Skipping optimizer state load because learned Taylor head parameters are new."
            )
        elif ckpt_load_optim:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if ckpt_load_scheduler and allowed_missing:
            rank0logger.info(
                "Skipping scheduler state load because learned Taylor head parameters are new."
            )
        elif ckpt_load_scheduler:
            scheduler.load_state_dict(checkpoint["scheduler"])
        rank0logger.info("Checkpoint state loaded.")


    if is_distributed:
        model = DDP(model, device_ids=[local_rank], static_graph=True)


    init_caches, compute_step = make_train_fns(model, real_model, device, device_type, is_distributed)

    if compile:
        compute_step = torch.compile(
            compute_step, fullgraph=False, mode="max-autotune" if autotune else "default"
        )
        rank0logger.info("Step function compiled with torch.compile.")

    barrier()

    train_loader = data.train_dataloader()




    caches_initialized = False
    block_mask = is_query = L_poke = None

    if rank == 0:
        logger.info("Starting training...")

    done = False
    for i, batch in enumerate(
        pbar := tqdm(endless_iter(train_loader), desc="Training", disable=rank != 0, initial=start_step)
    ):
        try:
            if not caches_initialized:
                block_mask, is_query, L_poke = init_caches(batch)
                caches_initialized = True

            flow_mask = batch.get("flow_loss_mask", None)
            optimizer.zero_grad()
            loss, metrics = compute_step(
                {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()},
                block_mask=block_mask,
                is_query=is_query,
                L_poke=L_poke,
                compute_metrics=True,
                flow_mask=flow_mask.to(device) if flow_mask is not None else None,
            )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()
            scheduler.step()

            avg_loss = (
                dist_nn.all_reduce(loss.detach().clone(), op=dist.ReduceOp.SUM) / world_size
                if is_distributed else loss.detach()
            )
            metrics = {
                k: (
                    dist_nn.all_reduce(v.detach(), op=dist.ReduceOp.SUM) / world_size
                    if is_distributed else v.detach()
                ).item()
                for k, v in metrics.items()
            }
            train_meta = {
                "loss": avg_loss.item(),
                "grad_norm": grad_norm.item(),
                "lr": scheduler.get_last_lr()[0],
            } | metrics

            pbar.set_postfix(train_meta)
            if wandb_enabled and rank == 0:
                import wandb
                wandb.log({f"train/{k}": v for k, v in train_meta.items()}, step=start_step + i)

            done = max_steps is not None and (start_step + i) >= max_steps
            if done:
                rank0logger.info(f"Reached max steps: {start_step + i} >= {max_steps}. Stopping training...")

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received, stopping training...")
            done = True

        if rank == 0 and (done or (i % checkpoint_freq == 0 and i > 0)):
            checkpoint = {
                "model": real_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": start_step + i,
            }
            ckpt_dir = out_path / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, ckpt_dir / f"checkpoint_{start_step + i:07}.pt")
            rank0logger.info(f"Saved checkpoint at step {start_step + i}.")

        if done:
            break

    barrier()
    rank0logger.info("Training stopped.")






def common_options(func):
    options = [
        click.option("--out-dir", default="outputs", show_default=True, help="Root output directory."),
        click.option("--max-steps", default=None, type=int, help="Stop after this many steps (None = run forever)."),
        click.option("--checkpoint-freq", default=25_000, show_default=True, help="Save a checkpoint every N steps."),
        click.option("--clip-grad-norm", default=1.0, show_default=True, type=float, help="Gradient clipping norm."),
        click.option("--compile/--no-compile", default=False, show_default=True, help="Use torch.compile."),
        click.option("--autotune/--no-autotune", default=False, show_default=True, help="Use max-autotune mode."),
        click.option("--load-checkpoint", default=None, type=click.Path(exists=True), help="Checkpoint to resume from."),
        click.option("--ckpt-load-step/--no-ckpt-load-step", default=True, show_default=True, help="Restore checkpoint step counter."),
        click.option("--ckpt-load-optim/--no-ckpt-load-optim", default=True, show_default=True, help="Restore optimizer state."),
        click.option("--ckpt-load-scheduler/--no-ckpt-load-scheduler", default=True, show_default=True, help="Restore scheduler state."),
        click.option("--lr", default=1e-4, show_default=True, type=float, help="Peak learning rate."),
        click.option("--weight-decay", default=1e-2, show_default=True, type=float, help="AdamW weight decay."),
        click.option("--warmup-steps", default=1_000, show_default=True, type=int, help="Linear LR warmup steps."),
        click.option("--scheduler", "scheduler_type", default="linear", show_default=True,
                     type=click.Choice(["linear", "cosine"]), help="LR decay schedule after warmup."),
        click.option("--wandb/--no-wandb", "wandb_enabled", default=False, show_default=True, help="Enable W&B logging."),
        click.option("--wandb-project", default="flow-poke-reasoner", show_default=True, help="W&B project name."),
    ]
    for opt in reversed(options):
        func = opt(func)
    return func






def load_preset(ctx, param, value):
    if value is None:
        return
    from mpc.checkpoint_config import load_config
    config = load_config(value)
    ctx.default_map = {"mpc": config, "myriad": config}


@click.group()
@click.option("--config", type=click.Path(exists=True, dir_okay=False),
              callback=load_preset, is_eager=True, expose_value=False,
              help="Training defaults as JSON; explicit command options override them.")
def cli():

    pass




@cli.command("myriad")
@common_options
@click.option("--tar-base", required=True, multiple=True, help="Base directory/directories containing .tar shards.")
@click.option("--train-shards", default=None, help="Glob pattern for training shards (default: all *.tar).")
@click.option("--batch-size", default=8, show_default=True, type=int, help="Training batch size.")
@click.option("--num-workers", default=4, show_default=True, type=int, help="DataLoader worker count.")
@click.option("--num-tracks", default=16, show_default=True, type=int, help="Number of tracks per sample.")
@click.option("--num-steps", default=16, show_default=True, type=int, help="Number of time steps per sequence.")
@click.option("--shuffle", default=500, show_default=True, type=int, help="WebDataset shuffle buffer (0 = off).")
@click.option("--use-taylor-confidence/--no-use-taylor-confidence", default=False, hidden=True)
@click.option("--use-learned-taylor-confidence/--no-use-learned-taylor-confidence", default=False, show_default=True)
@click.option("--use-dense-taylor-confidence/--no-use-dense-taylor-confidence", default=False, show_default=True)
@click.option("--taylor-gate-eps", default=0.1, show_default=True, type=float)
@click.option("--taylor-conf-dropout", default=0.0, show_default=True, type=float)
@click.option("--taylor-conf-loss-weight", default=0.1, show_default=True, type=float)
@click.option("--taylor-dense-high-weight-alpha", default=0.0, show_default=True, type=float)
@click.option(
    "--taylor-integration-mode",
    default="scalar_gate",
    show_default=True,
    type=click.Choice(["none", "scalar_gate", "vector_film", "concat"]),
)
@click.option(
    "--taylor-injection-location",
    default="pre_query",
    show_default=True,
    type=click.Choice(["pre_query", "post_query", "post_embedder"]),
)
@click.option(
    "--taylor-fusion-stream",
    default="motion",
    show_default=True,
    type=click.Choice(["motion", "image", "both"]),
)
@click.option(
    "--taylor-prior-query-strategy",
    default="constant",
    show_default=True,
    type=click.Choice(["constant", "static", "dynamic"]),
)
@click.option(
    "--taylor-prior-control",
    default="spatial",
    show_default=True,
    type=click.Choice(["spatial", "global"]),
)
@click.option(
    "--taylor-estimator-input",
    default="visual_sparse_motion",
    show_default=True,
    type=click.Choice(["visual_sparse_motion", "visual", "sparse_motion"]),
)
@click.option(
    "--taylor-prior-source",
    default="learned",
    show_default=True,
    type=click.Choice(["learned", "raw_motion"]),
)
def train_2d(
    tar_base,
    train_shards,
    batch_size,
    num_workers,
    num_tracks,
    num_steps,
    shuffle,
    use_taylor_confidence,
    use_learned_taylor_confidence,
    use_dense_taylor_confidence,
    taylor_gate_eps,
    taylor_conf_dropout,
    taylor_conf_loss_weight,
    taylor_dense_high_weight_alpha,
    taylor_integration_mode,
    taylor_injection_location,
    taylor_fusion_stream,
    taylor_prior_query_strategy,
    taylor_prior_control,
    taylor_estimator_input,
    taylor_prior_source,
    **common_kwargs,
):

    from mpc.model import MyriadStepByStep_Large
    from mpc.data import TrackerShardsDataModule

    if use_dense_taylor_confidence and not use_learned_taylor_confidence:
        raise click.UsageError("--use-dense-taylor-confidence requires --use-learned-taylor-confidence.")
    if use_taylor_confidence:
        raise click.UsageError(
            "Sparse --use-taylor-confidence was removed. "
            "Use --use-learned-taylor-confidence --use-dense-taylor-confidence."
        )
    if use_learned_taylor_confidence and not use_dense_taylor_confidence:
        raise click.UsageError(
            "Sparse learned Taylor confidence was removed. "
            "Use --use-learned-taylor-confidence --use-dense-taylor-confidence."
        )

    data = TrackerShardsDataModule(
        tar_base=list(tar_base),
        batch_size=batch_size,
        num_workers=num_workers,
        num_tracks=num_tracks,
        num_steps=num_steps,
        train={"shards": train_shards, "shuffle": shuffle},
        use_dense_taylor_confidence=use_dense_taylor_confidence,
    )

    config_dict = dict(
        model="large", dataset="2d",
        tar_base=list(tar_base), batch_size=batch_size,
        num_workers=num_workers, num_tracks=num_tracks, num_steps=num_steps,
        train_shards=train_shards,
        use_learned_taylor_confidence=use_learned_taylor_confidence,
        use_dense_taylor_confidence=use_dense_taylor_confidence,
        taylor_gate_eps=taylor_gate_eps,
        taylor_conf_dropout=taylor_conf_dropout,
        taylor_conf_loss_weight=taylor_conf_loss_weight,
        taylor_dense_high_weight_alpha=taylor_dense_high_weight_alpha,
        taylor_integration_mode=taylor_integration_mode,
        taylor_injection_location=taylor_injection_location,
        taylor_fusion_stream=taylor_fusion_stream,
        taylor_prior_query_strategy=taylor_prior_query_strategy,
        taylor_prior_control=taylor_prior_control,
        taylor_estimator_input=taylor_estimator_input,
        taylor_prior_source=taylor_prior_source,
        **common_kwargs,
    )
    make_train_fns = partial(
        myriad_make_train_fns,
        use_learned_taylor_confidence=use_learned_taylor_confidence,
        use_dense_taylor_confidence=use_dense_taylor_confidence,
        taylor_gate_eps=taylor_gate_eps,
        taylor_conf_dropout=taylor_conf_dropout,
        taylor_conf_loss_weight=taylor_conf_loss_weight,
        taylor_dense_high_weight_alpha=taylor_dense_high_weight_alpha,
        taylor_integration_mode=taylor_integration_mode,
        taylor_injection_location=taylor_injection_location,
        taylor_prior_query_strategy=taylor_prior_query_strategy,
        taylor_prior_control=taylor_prior_control,
    )
    _train(
        data=data,
        model_cls=partial(
            MyriadStepByStep_Large,
            learned_taylor_confidence=use_learned_taylor_confidence,
            dense_taylor_confidence=use_dense_taylor_confidence,
            taylor_integration_mode=taylor_integration_mode,
            taylor_injection_location=taylor_injection_location,
            taylor_fusion_stream=taylor_fusion_stream,
            taylor_prior_query_strategy=taylor_prior_query_strategy,
            taylor_prior_control=taylor_prior_control,
            taylor_estimator_input=taylor_estimator_input,
            taylor_prior_source=taylor_prior_source,
        ),
        make_train_fns=make_train_fns,
        config_dict=config_dict,
        **common_kwargs,
    )





cli.add_command(train_2d, name="mpc")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)

    try:
        cli()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
