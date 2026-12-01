#!/usr/bin/env python3
"""
Resample variable-length trajectories to fixed length T=50.
Uses linear interpolation for trajectories, nearest-neighbor for actions.

This ensures all trajectories have consistent length for VAE training.
"""

import argparse
import numpy as np
from scipy import interpolate
from pathlib import Path


def resample_trajectory(traj: np.ndarray, target_len: int = 50) -> np.ndarray:
    """Resample trajectory to target length using linear interpolation.

    NOTE ON DIMS 3:6 -- they are ROTATION VECTORS, and this lerps them. That
    looks wrong (whole_body_ik.resample_trajectory uses Slerp and its docstring
    warns that lerping rotvecs "distorts badly for large deltas"), so it was
    measured on all 21 demo episodes on 2026-08-01:

        native -> T=50 -> native round trip, geodesic angle error
        lerp   0.9088 deg mean / 7.7143 deg worst
        Slerp  0.9087 deg mean / 7.7143 deg worst

    A difference of 0.0001 deg. The warning is about interpolating between two
    FAR-APART rotations; native episodes are 330-590 steps, so adjacent samples
    differ by a fraction of a degree and lerp agrees with Slerp to second order.
    The 0.91 deg that remains is decimation loss from ~400 steps down to 50, and
    no interpolation rule fixes that.

    So this stays as it is. Do NOT regenerate datasets on account of it.
    Evidence: scratch/2026-08-01-refactor-plan/rot_resample_error.json
    """
    T_orig = len(traj)
    if T_orig == target_len:
        return traj.astype(np.float32)

    if T_orig == 1:
        return np.repeat(traj, target_len, axis=0).astype(np.float32)

    t_orig = np.linspace(0, 1, T_orig)
    t_new = np.linspace(0, 1, target_len)

    resampled = np.zeros((target_len, traj.shape[1]), dtype=np.float32)
    for dim in range(traj.shape[1]):
        f = interpolate.interp1d(t_orig, traj[:, dim], kind='linear')
        resampled[:, dim] = f(t_new)

    return resampled


def resample_actions(actions: np.ndarray, target_len: int = 50) -> np.ndarray:
    """Resample actions to target length using nearest-neighbor."""
    T_orig = len(actions)
    if T_orig == target_len:
        return actions.astype(np.float32)

    if T_orig == 1:
        return np.repeat(actions, target_len, axis=0).astype(np.float32)

    indices = np.linspace(0, T_orig - 1, target_len).astype(int)
    return actions[indices].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Resample trajectories to fixed length")
    parser.add_argument("--input", type=str, required=True, help="Input NPZ file")
    parser.add_argument("--output", type=str, required=True, help="Output NPZ file")
    parser.add_argument("--target_len", type=int, default=50, help="Target sequence length")
    args = parser.parse_args()

    print("=" * 60)
    print("Trajectory Resampling")
    print("=" * 60)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Target length: {args.target_len}")
    print()

    print(f"Loading {args.input}...")
    data = np.load(args.input, allow_pickle=True)

    trajectories = data["trajectories"]

    # Check if already resampled (fixed shape)
    if trajectories.dtype != object:
        print(f"Data appears to already be resampled (shape: {trajectories.shape})")
        print("Proceeding anyway...")
        trajectories_list = [trajectories[i] for i in range(len(trajectories))]
    else:
        trajectories_list = list(trajectories)

    print(f"Resampling {len(trajectories_list)} trajectories to T={args.target_len}...")

    # Get original trajectory lengths
    orig_lengths = [len(t) for t in trajectories_list]
    print(f"  Original lengths: min={min(orig_lengths)}, max={max(orig_lengths)}, mean={np.mean(orig_lengths):.1f}")

    resampled_trajs = []
    for i, traj in enumerate(trajectories_list):
        resampled_trajs.append(resample_trajectory(traj, args.target_len))
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i + 1}/{len(trajectories_list)}")

    resampled_trajs = np.array(resampled_trajs, dtype=np.float32)

    # Handle actions if present
    resampled_actions = None
    if "actions" in data.files:
        actions = data["actions"]
        if actions.dtype != object:
            actions_list = [actions[i] for i in range(len(actions))]
        else:
            actions_list = list(actions)

        print(f"Resampling {len(actions_list)} action sequences...")
        resampled_actions = []
        for acts in actions_list:
            resampled_actions.append(resample_actions(acts, args.target_len))
        resampled_actions = np.array(resampled_actions, dtype=np.float32)

    # Build save dict preserving metadata
    save_dict = {}

    # Add resampled data
    save_dict["trajectories"] = resampled_trajs
    if resampled_actions is not None:
        save_dict["actions"] = resampled_actions

    # Preserve other fields
    for key in data.files:
        if key not in ["trajectories", "actions", "desc"]:
            save_dict[key] = data[key]

    # Update description
    old_desc = str(data.get("desc", ""))
    save_dict["desc"] = f"Resampled to T={args.target_len}. {old_desc}"

    # Save
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **save_dict)

    print()
    print("=" * 60)
    print("Resampling Complete")
    print("=" * 60)
    print(f"Saved to: {args.output}")
    print(f"Trajectories shape: {resampled_trajs.shape}")
    if resampled_actions is not None:
        print(f"Actions shape: {resampled_actions.shape}")
    print()
    print("Dataset features after resampling:")
    print(f"  - trajectories: ({resampled_trajs.shape[0]}, {resampled_trajs.shape[1]}, {resampled_trajs.shape[2]}) = (N, T, 6)")
    print(f"    Features: [x, y, z, roll, pitch, yaw]")
    if resampled_actions is not None:
        print(f"  - actions: ({resampled_actions.shape[0]}, {resampled_actions.shape[1]}, {resampled_actions.shape[2]}) = (N, T, 4)")
        print(f"    Features: [dx, dy, dz, gripper]")
    print(f"  - openness: ({len(data['openness'])},) = final door openness [0, 1]")


if __name__ == "__main__":
    main()
