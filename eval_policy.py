"""
Evaluate a trained diffusion policy checkpoint on the shadow hand side-grasp dataset.

Usage:
    python eval_policy.py --checkpoint <path_to_ckpt>

Loads the checkpoint, runs inference on episodes from the zarr dataset,
and reports action prediction error vs ground truth.
"""

import sys
import os
import argparse
import numpy as np
import torch
import zarr
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)

from diffusion_policy.workspace.train_diffusion_unet_image_workspace import TrainDiffusionUnetImageWorkspace


def load_policy(ckpt_path, device='cuda:0'):
    """Load policy from checkpoint."""
    payload = torch.load(open(ckpt_path, 'rb'), pickle_module=__import__('dill'), map_location='cpu')
    cfg = payload['cfg']

    workspace = TrainDiffusionUnetImageWorkspace(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    # Use EMA model if available
    if workspace.ema_model is not None:
        policy = workspace.ema_model
        print("Using EMA model")
    else:
        policy = workspace.model
        print("Using base model")

    policy.to(device)
    policy.eval()
    return policy, cfg


def load_episodes(zarr_path, n_episodes=5):
    """Load a few episodes from the zarr dataset."""
    root = zarr.open(store=zarr_path, mode='r')
    episode_ends = np.asarray(root['meta']['episode_ends'])

    episodes = []
    for i in range(min(n_episodes, len(episode_ends))):
        start = 0 if i == 0 else int(episode_ends[i - 1])
        end = int(episode_ends[i])
        ep = {
            'img_fixed': np.asarray(root['data']['img_fixed'][start:end]),
            'state': np.asarray(root['data']['state'][start:end]),
            'action': np.asarray(root['data']['action'][start:end]),
        }
        episodes.append(ep)
    return episodes


def evaluate_episode(policy, episode, n_obs_steps, n_action_steps, horizon, device='cuda:0'):
    """Run policy inference on an episode and compare with ground truth."""
    T = len(episode['action'])
    all_pred_actions = []
    all_gt_actions = []

    # Slide through the episode
    for t in range(n_obs_steps - 1, T - n_action_steps + 1, n_action_steps):
        # Build obs_dict: (B=1, T_obs, ...)
        obs_start = t - n_obs_steps + 1
        img = episode['img_fixed'][obs_start:t + 1]  # (T_obs, H, W, 3)
        img = np.moveaxis(img, -1, 1).astype(np.float32) / 255.0  # (T_obs, 3, H, W)
        state = episode['state'][obs_start:t + 1].astype(np.float32)  # (T_obs, 34)

        obs_dict = {
            'img_fixed': torch.from_numpy(img).unsqueeze(0).to(device),  # (1, T_obs, 3, H, W)
            'state': torch.from_numpy(state).unsqueeze(0).to(device),    # (1, T_obs, 34)
        }

        with torch.no_grad():
            result = policy.predict_action(obs_dict)

        pred_action = result['action'][0].cpu().numpy()  # (n_action_steps, 26)
        gt_action = episode['action'][t:t + n_action_steps].astype(np.float32)

        n_valid = min(len(pred_action), len(gt_action))
        if n_valid > 0:
            all_pred_actions.append(pred_action[:n_valid])
            all_gt_actions.append(gt_action[:n_valid])

    if not all_pred_actions:
        return None

    all_pred = np.concatenate(all_pred_actions, axis=0)
    all_gt = np.concatenate(all_gt_actions, axis=0)

    mse = np.mean((all_pred - all_gt) ** 2)
    mae = np.mean(np.abs(all_pred - all_gt))
    # Per-dimension MAE
    dim_mae = np.mean(np.abs(all_pred - all_gt), axis=0)

    return {
        'mse': mse,
        'mae': mae,
        'dim_mae': dim_mae,
        'n_steps': len(all_pred),
        'pred': all_pred,
        'gt': all_gt,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--zarr_path', type=str,
                        default='/workspace/forge/data/side_grasp_demos/replay_buffer.zarr')
    parser.add_argument('--n_episodes', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--save_plot', type=str, default=None,
                        help='Path to save action comparison plot (e.g. eval_plot.png)')
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    policy, cfg = load_policy(args.checkpoint, args.device)

    n_obs_steps = cfg.n_obs_steps
    n_action_steps = cfg.n_action_steps
    horizon = cfg.horizon
    print(f"Config: n_obs_steps={n_obs_steps}, n_action_steps={n_action_steps}, horizon={horizon}")

    print(f"\nLoading {args.n_episodes} episodes from {args.zarr_path}")
    episodes = load_episodes(args.zarr_path, args.n_episodes)

    print(f"\n{'='*60}")
    print(f"{'Episode':>8} | {'Steps':>6} | {'MSE':>10} | {'MAE':>10}")
    print(f"{'-'*60}")

    all_results = []
    for i, ep in enumerate(episodes):
        result = evaluate_episode(policy, ep, n_obs_steps, n_action_steps, horizon, args.device)
        if result is not None:
            all_results.append(result)
            print(f"{'#' + str(i):>8} | {result['n_steps']:>6} | {result['mse']:>10.6f} | {result['mae']:>10.6f}")
        else:
            print(f"{'#' + str(i):>8} | skipped (too short)")

    if all_results:
        avg_mse = np.mean([r['mse'] for r in all_results])
        avg_mae = np.mean([r['mae'] for r in all_results])
        print(f"{'-'*60}")
        print(f"{'Average':>8} | {'':>6} | {avg_mse:>10.6f} | {avg_mae:>10.6f}")
        print(f"{'='*60}")

        # Action range context
        all_gt = np.concatenate([r['gt'] for r in all_results], axis=0)
        action_range = np.max(all_gt, axis=0) - np.min(all_gt, axis=0)
        print(f"\nAction range (GT):  min={np.min(all_gt):.3f}, max={np.max(all_gt):.3f}")
        print(f"Mean action range per dim: {np.mean(action_range):.3f}")
        print(f"Relative MAE (MAE / action_range): {avg_mae / np.mean(action_range):.2%}")

        # Per-dimension analysis
        all_dim_mae = np.stack([r['dim_mae'] for r in all_results])
        mean_dim_mae = np.mean(all_dim_mae, axis=0)
        print(f"\nPer-dimension MAE (26 action dims):")
        print(f"  Max dim: {np.argmax(mean_dim_mae)} (MAE={np.max(mean_dim_mae):.6f})")
        print(f"  Min dim: {np.argmin(mean_dim_mae)} (MAE={np.min(mean_dim_mae):.6f})")
        print(f"  Mean:    {np.mean(mean_dim_mae):.6f}")

    # Save plot if requested
    if args.save_plot and all_results:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            result = all_results[0]
            pred, gt = result['pred'], result['gt']
            n_dims_to_plot = min(6, pred.shape[1])

            fig, axes = plt.subplots(n_dims_to_plot, 1, figsize=(14, 3 * n_dims_to_plot), sharex=True)
            if n_dims_to_plot == 1:
                axes = [axes]
            for d in range(n_dims_to_plot):
                axes[d].plot(gt[:, d], label='Ground Truth', alpha=0.8)
                axes[d].plot(pred[:, d], label='Predicted', alpha=0.8, linestyle='--')
                axes[d].set_ylabel(f'Action dim {d}')
                axes[d].legend(loc='upper right', fontsize=8)
                axes[d].grid(True, alpha=0.3)
            axes[-1].set_xlabel('Step')
            fig.suptitle('Diffusion Policy: Predicted vs Ground Truth Actions (Episode 0)')
            plt.tight_layout()
            plt.savefig(args.save_plot, dpi=150)
            print(f"\nPlot saved to {args.save_plot}")
        except ImportError:
            print("\nmatplotlib not available, skipping plot")


if __name__ == '__main__':
    main()
