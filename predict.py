import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Predict trajectories from one image and two observed point positions.')
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True,
                        help="NPY array [2,N,2], xy coordinates normalized to [0,1].")
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--out-path", type=Path, default=Path("outputs/prediction"))
    parser.add_argument("--frames", type=int, default=32, help="Includes the two observed positions.")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from mpc.checkpoint import get_model
    from mpc.evaluation import seed_everything
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = np.load(args.points, allow_pickle=False)
    if points.ndim != 3 or points.shape[0] != 2 or points.shape[2] != 2 or points.shape[1] < 1:
        parser.error("points must have shape [2,N,2] with N >= 1")
    if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
        parser.error("points must contain finite xy coordinates in [0,1]")
    if args.frames < 3 or args.fps <= 0 or args.ensemble_size < 1:
        parser.error("require frames >= 3, fps > 0, ensemble-size >= 1")
    if not torch.cuda.is_available():
        raise RuntimeError("Full trajectory inference requires CUDA.")
    model = get_model("openset", str(args.ckpt_path), compile_mode="none")
    seed_everything(args.seed)
    image = Image.open(args.image).convert("RGB")
    batch = args.ensemble_size
    img = (to_tensor(image).unsqueeze(0).cuda() * 2 - 1).repeat(batch, 1, 1, 1)
    given = torch.as_tensor(points, dtype=torch.float32, device="cuda").reshape(1, -1, 2).repeat(batch, 1, 1)
    times = torch.arange(args.frames, device="cuda", dtype=torch.float32)[None].repeat(batch, 1) * (30 / args.fps)
    with torch.no_grad():
        trajectories = model.predict_simulate(
            n_traj=points.shape[1], ts=times, given_pos=given,
            camera_static=True, d_img=model.embed_image(img),
            verbose=True, flow_taylor_order=1,
        ).float().cpu().numpy()
    args.out_path.mkdir(parents=True, exist_ok=True)
    np.save(args.out_path / "trajectories.npy", trajectories)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(image)
    for track in trajectories[0].transpose(1, 0, 2):
        ax.plot(track[:, 0] * image.width, track[:, 1] * image.height, linewidth=2)
    ax.set_title("MPC — first sampled future (no ground-truth selection)")
    ax.axis("off")
    fig.savefig(args.out_path / "prediction.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print(f"Saved {trajectories.shape} trajectories and prediction.png to {args.out_path}")


if __name__ == "__main__":
    main()
