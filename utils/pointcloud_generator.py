"""
High-level point cloud generation wrapper for integration with data collection.

Usage:
    generator = PointCloudGenerator(usd_path="/path/to/scene.usd")
    generator.generate_for_episode(data_dir, parquet_path, waypoints_data)
"""

import os
import json
import numpy as np
from utils.usd_to_pointcloud import (
    convert_usd_to_colored_ply_with_trajectory,
    load_waypoints_file,
    find_trajectory_dirs,
    find_episode_parquet_files,
)


class PointCloudGenerator:
    """
    High-level wrapper for generating point clouds from USD files with trajectories.

    Can be used standalone or integrated into the data collection pipeline.
    """

    def __init__(self, usd_path, base_url=None, resolution=0.025, colormap='jet',
                 root_path=None, show_planned_trajectory=True,
                 show_actual_trajectory=True, path_height=1.0,
                 floor_esdf_2d=False, floor_z=0.0, floor_eps=0.02,
                 obstacle_height=0.1, max_dist=1.0):
        """
        Initialize PointCloudGenerator.

        Args:
            usd_path: Path to the USD file (absolute, or relative to base_url)
            base_url: Base URL for resolving relative usd_path
            resolution: Point cloud resolution in meters
            colormap: Matplotlib colormap name for height-based coloring
            root_path: USD stage root path override
            show_planned_trajectory: Include planned waypoints in output
            show_actual_trajectory: Include actual trajectory from parquet
            path_height: Height for trajectory visualization
            floor_esdf_2d: Generate 2D floor ESDF instead of 3D
            floor_z: Floor Z value for ESDF
            floor_eps: Floor thickness tolerance
            obstacle_height: Obstacle height threshold
            max_dist: Max distance for ESDF color normalization
        """
        if base_url and not os.path.isabs(usd_path):
            self.usd_path = os.path.normpath(os.path.join(base_url, usd_path))
        else:
            self.usd_path = usd_path

        self.resolution = resolution
        self.colormap = colormap
        self.root_path = root_path
        self.show_planned_trajectory = show_planned_trajectory
        self.show_actual_trajectory = show_actual_trajectory
        self.path_height = path_height
        self.floor_esdf_2d = floor_esdf_2d
        self.floor_z = floor_z
        self.floor_eps = floor_eps
        self.obstacle_height = obstacle_height
        self.max_dist = max_dist

    def generate_for_episode(self, data_dir, parquet_path, waypoints_data=None):
        """
        Generate point cloud PLY for a single episode.

        Args:
            data_dir: Directory to save the output PLY file
            parquet_path: Path to the episode parquet file
            waypoints_data: Optional waypoints dictionary (with 'waypoints' key)

        Returns:
            tuple: (success: bool, message: str, output_path: str or None)
        """
        os.makedirs(data_dir, exist_ok=True)

        episode_name = os.path.splitext(os.path.basename(parquet_path))[0]
        output_ply_path = os.path.join(data_dir, f"{episode_name}.ply")

        if not os.path.exists(self.usd_path):
            return False, f"USD file not found: {self.usd_path}", None

        success, message, point_count = convert_usd_to_colored_ply_with_trajectory(
            usd_file=self.usd_path,
            output_ply_path=output_ply_path,
            parquet_path=parquet_path if self.show_actual_trajectory else None,
            waypoints_data=waypoints_data,
            resolution=self.resolution,
            colormap=self.colormap,
            root_path=self.root_path,
            show_planned_trajectory=self.show_planned_trajectory,
            show_actual_trajectory=self.show_actual_trajectory,
            path_height=self.path_height,
            floor_esdf_2d=self.floor_esdf_2d,
            floor_z=self.floor_z,
            floor_eps=self.floor_eps,
            obstacle_height=self.obstacle_height,
            max_dist=self.max_dist,
        )

        if success:
            return True, message, output_ply_path
        else:
            return False, message, None

    @classmethod
    def from_config(cls, cfg):
        """
        Create a PointCloudGenerator from a Hydra config object.

        Expects cfg.pointcloud section with fields:
            enabled, resolution, colormap, show_planned_trajectory,
            show_actual_trajectory, path_height, floor_esdf_2d, etc.

        Args:
            cfg: Hydra/OmegaConf config object

        Returns:
            PointCloudGenerator instance or None if not configured
        """
        if not hasattr(cfg, 'pointcloud') or not getattr(cfg.pointcloud, 'enabled', False):
            return None

        usd_path = cfg.usd_path if hasattr(cfg, 'usd_path') else None
        if usd_path is None:
            print("[WARNING] pointcloud enabled but usd_path not found in config")
            return None

        # Resolve relative usd_path to absolute (same as main.py does for Isaac Sim)
        if not os.path.isabs(usd_path):
            usd_path = os.path.abspath(usd_path)

        if not os.path.exists(usd_path):
            print(f"[WARNING] USD file not found after path resolution: {usd_path}")
            return None

        return cls(
            usd_path=usd_path,
            resolution=getattr(cfg.pointcloud, 'resolution', 0.025),
            colormap=getattr(cfg.pointcloud, 'colormap', 'jet'),
            root_path=getattr(cfg.pointcloud, 'root_path', None),
            show_planned_trajectory=getattr(cfg.pointcloud, 'show_planned_trajectory', True),
            show_actual_trajectory=getattr(cfg.pointcloud, 'show_actual_trajectory', True),
            path_height=getattr(cfg.pointcloud, 'path_height', 1.0),
            floor_esdf_2d=getattr(cfg.pointcloud, 'floor_esdf_2d', False),
            floor_z=getattr(cfg.pointcloud, 'floor_z', 0.0),
            floor_eps=getattr(cfg.pointcloud, 'floor_eps', 0.02),
            obstacle_height=getattr(cfg.pointcloud, 'obstacle_height', 0.1),
            max_dist=getattr(cfg.pointcloud, 'max_dist', 1.0),
        )
