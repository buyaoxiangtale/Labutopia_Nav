#!/usr/bin/env python3
"""
Generate point clouds from USD files with trajectory visualization.

Standalone CLI script that can process collections in batch mode
or convert a single USD file.

Usage:
    # Batch mode (process entire collection)
    python scripts/generate_pointclouds.py \\
        --config_path /path/to/config.yaml \\
        --base_url /home/pjlab/fbh/LabUtopia

    # Single USD mode
    python scripts/generate_pointclouds.py \\
        --usd_file /path/to/scene.usd \\
        --output_ply /path/to/output.ply \\
        --parquet_path /path/to/episode.parquet
"""

import os
import sys
import argparse
import json
import yaml

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from utils.usd_to_pointcloud import (
    convert_usd_to_colored_ply_with_trajectory,
    load_waypoints_file,
    find_trajectory_dirs,
    find_episode_parquet_files,
)


def read_config(config_path):
    """Read config.yaml and extract usd_path."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if 'usd_path' not in config:
        raise ValueError("usd_path not found in config.yaml")

    return config


def process_collection(config_path, base_url, args):
    """Process entire collection."""
    print(f"Reading config from: {config_path}")
    config = read_config(config_path)
    usd_rel_path = config['usd_path']
    print(f"  USD relative path: {usd_rel_path}")

    usd_file = os.path.join(base_url, usd_rel_path)
    usd_file = os.path.normpath(usd_file)

    if not os.path.exists(usd_file):
        raise FileNotFoundError(f"USD file not found: {usd_file}")

    print(f"  USD full path: {usd_file}")
    print(f"  USD file size: {os.path.getsize(usd_file) / 1024 / 1024:.2f} MB")

    collection_dir = os.path.dirname(config_path)

    trajectory_dirs = find_trajectory_dirs(collection_dir)
    print(f"\nFound {len(trajectory_dirs)} trajectory/directories")

    if len(trajectory_dirs) == 0:
        print("[WARNING] No trajectory directories found")
        return 0, 0, 0

    total_success = 0
    total_episodes = 0
    total_points = 0

    for traj_dir in trajectory_dirs:
        traj_name = os.path.basename(traj_dir)
        print(f"\n{'='*60}")
        print(f"Processing: {traj_name}")
        print(f"{'='*60}")

        try:
            traj_idx = int(traj_name.split('_')[-1])
        except ValueError:
            traj_idx = None

        episodes = find_episode_parquet_files(traj_dir)

        if len(episodes) == 0:
            print(f"[WARNING] No episode parquet files found")
            continue

        print(f"Found {len(episodes)} episode(s)")

        for parquet_path, episode_name, episode_idx in episodes:
            parquet_dir = os.path.dirname(parquet_path)

            output_with_traj = os.path.join(parquet_dir, f"{episode_name}.ply")

            print(f"\nProcessing episode: {episode_name}")
            print(f"  Parquet: {parquet_path}")
            print(f"  Output: {output_with_traj}")

            if os.path.exists(output_with_traj) and not args.overwrite:
                print(f"  [SKIP] Output file exists")
                total_success += 1
                total_episodes += 1
                continue

            waypoints_data = load_waypoints_file(collection_dir, traj_idx, episode_idx)
            if waypoints_data:
                print(f"  Waypoints: {waypoints_data.get('num_waypoints', 'N/A')} points, "
                      f"success={waypoints_data.get('is_success', 'N/A')}")
            else:
                print(f"  [INFO] No waypoints file found")

            success, message, point_count = convert_usd_to_colored_ply_with_trajectory(
                usd_file,
                output_with_traj,
                parquet_path if args.show_actual_trajectory else None,
                waypoints_data,
                resolution=args.resolution,
                colormap=args.colormap,
                root_path=args.root_path,
                show_planned_trajectory=args.show_planned_trajectory,
                show_actual_trajectory=args.show_actual_trajectory,
                path_height=args.path_height,
                floor_esdf_2d=args.floor_esdf_2d,
                floor_z=args.floor_z,
                floor_eps=args.floor_eps,
                obstacle_height=args.obstacle_height,
                max_dist=args.max_dist,
            )

            if success:
                print(f"  [SUCCESS] {message}")
                total_success += 1
                total_points += point_count
            else:
                print(f"  [ERROR] {message}")

            total_episodes += 1

    return total_success, total_episodes, total_points


def main():
    parser = argparse.ArgumentParser(
        description='Generate point clouds from USD files with trajectory visualization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Batch mode - process entire collection
  python scripts/generate_pointclouds.py \\
      --config_path /path/to/config.yaml \\
      --base_url /home/pjlab/fbh/LabUtopia

  # Single USD mode
  python scripts/generate_pointclouds.py \\
      --usd_file /path/to/scene.usd \\
      --output_ply /path/to/output.ply

  # With waypoints and trajectory
  python scripts/generate_pointclouds.py \\
      --usd_file /path/to/scene.usd \\
      --output_ply output.ply \\
      --waypoints_json waypoints.json \\
      --parquet_path episode_000000.parquet
        """
    )

    # Inputs (either config mode OR single-usd mode)
    parser.add_argument("--config_path", type=str, default=None,
                        help="Path to collection config.yaml (config mode)")
    parser.add_argument("--base_url", type=str, default=None,
                        help="Base directory for resolving usd_path from config (config mode)")
    parser.add_argument("--usd_file", type=str, default=None,
                        help="Single USD file path (single-usd test mode)")
    parser.add_argument("--output_ply", type=str, default=None,
                        help="Output PLY path (single-usd test mode)")
    parser.add_argument("--waypoints_json", type=str, default=None,
                        help="Waypoints JSON path (single-usd test mode)")
    parser.add_argument("--parquet_path", type=str, default=None,
                        help="Episode parquet path for actual trajectory (single-usd test mode)")

    # Point cloud options
    parser.add_argument("--resolution", type=float, default=0.025)
    parser.add_argument("--colormap", type=str, default='jet')
    parser.add_argument("--root_path", type=str, default=None)

    # Trajectory options
    parser.add_argument("--show_planned_trajectory", type=int, default=1,
                        help='Show planned trajectory from waypoints (default: 1)')
    parser.add_argument("--show_actual_trajectory", type=int, default=1,
                        help='Show actual trajectory from parquet (default: 1)')
    parser.add_argument("--path_height", type=float, default=1.0,
                        help='Height for trajectory paths (default: 1.0)')

    # ESDF options
    parser.add_argument("--floor_esdf_2d", action='store_true',
                        help='Generate 2D floor ESDF instead of height-colored 3D point cloud')
    parser.add_argument("--floor_z", type=float, default=0.0,
                        help='Floor Z value for ESDF (default: 0.0)')
    parser.add_argument("--floor_eps", type=float, default=0.02,
                        help='Floor thickness tolerance (default: 0.02)')
    parser.add_argument("--obstacle_height", type=float, default=0.1,
                        help='Obstacle height threshold (default: 0.1)')
    parser.add_argument("--max_dist", type=float, default=1.0,
                        help='Max distance for ESDF color normalization (default: 1.0)')

    # Other options
    parser.add_argument("--overwrite", action='store_true')

    args = parser.parse_args()

    # Validate mode
    is_single_usd_mode = args.usd_file is not None
    is_config_mode = args.config_path is not None

    if is_single_usd_mode:
        if not os.path.exists(args.usd_file):
            print(f"[ERROR] USD file not found: {args.usd_file}")
            return 1
        if args.output_ply is None:
            print("[ERROR] --output_ply is required in single-usd mode")
            return 1
    else:
        if args.config_path is None or args.base_url is None:
            print("[ERROR] Config mode requires --config_path and --base_url "
                  "(or use --usd_file for single-usd mode)")
            return 1
        if not os.path.exists(args.config_path):
            print(f"[ERROR] Config file not found: {args.config_path}")
            return 1

    try:
        print("="*60)
        print("USD to PLY with Trajectory Visualization")
        print("="*60)
        print(f"Resolution: {args.resolution}m")
        print(f"Colormap: {args.colormap}")
        print(f"Show planned trajectory: {bool(args.show_planned_trajectory)}")
        print(f"Show actual trajectory: {bool(args.show_actual_trajectory)}")
        print(f"Path height: {args.path_height}m")
        print(f"Floor ESDF 2D: {args.floor_esdf_2d}")
        if args.floor_esdf_2d:
            print(f"  floor_z={args.floor_z}, floor_eps={args.floor_eps}, "
                  f"obstacle_height={args.obstacle_height}, max_dist={args.max_dist}")
        print("="*60)

        if is_single_usd_mode:
            waypoints_data = None
            if args.waypoints_json:
                if not os.path.exists(args.waypoints_json):
                    print(f"[ERROR] waypoints_json not found: {args.waypoints_json}")
                    return 1
                with open(args.waypoints_json, "r") as f:
                    wp = json.load(f)
                if isinstance(wp, dict):
                    waypoints_data = wp
                elif isinstance(wp, list):
                    waypoints_data = {"waypoints": wp, "num_waypoints": len(wp)}
                else:
                    print(f"[ERROR] Unsupported waypoints_json format: {type(wp)}")
                    return 1

            ok, msg, point_count = convert_usd_to_colored_ply_with_trajectory(
                args.usd_file,
                args.output_ply,
                args.parquet_path if args.show_actual_trajectory else None,
                waypoints_data,
                resolution=args.resolution,
                colormap=args.colormap,
                root_path=args.root_path,
                show_planned_trajectory=args.show_planned_trajectory,
                show_actual_trajectory=args.show_actual_trajectory,
                path_height=args.path_height,
                floor_esdf_2d=args.floor_esdf_2d,
                floor_z=args.floor_z,
                floor_eps=args.floor_eps,
                obstacle_height=args.obstacle_height,
                max_dist=args.max_dist,
            )
            if ok:
                print(f"[SUCCESS] {msg}")
                print(f"Saved to: {args.output_ply}")
                return 0
            print(f"[ERROR] {msg}")
            return 1
        else:
            success_count, total_count, total_points = process_collection(
                args.config_path, args.base_url, args
            )

            print("\n" + "="*60)
            print("Processing Complete!")
            print("="*60)
            print(f"Total episodes: {total_count}")
            print(f"Successful: {success_count}")
            print(f"Failed: {total_count - success_count}")
            print(f"Total points: {total_points:,}")
            if success_count > 0:
                print(f"Average points: {total_points // success_count:,}")
            print("="*60)

            return 0 if success_count == total_count else 1

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
