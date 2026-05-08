"""
USD to Point Cloud conversion utilities.

Integrates USD mesh parsing and trajectory visualization for navigation data collection.
Core functions ported from usd2ply/src/usd_utils.py and usd2ply/scripts/convert_usd_with_trajectory.py.
"""

import os
import json
import numpy as np
import open3d as o3d
from pxr import Usd, UsdGeom
from tqdm import tqdm


# ===========================================
# USD Prim Helpers
# ===========================================

def to_list(data):
    """Convert USD attribute data to Python list."""
    res = []
    if data is not None:
        res = [_ for _ in data]
    return res


def IsEmpty(prim):
    """Check if a prim has no children."""
    children = prim.GetChildren()
    return len(children) == 0


def IsObjXform(prim):
    """Check if a prim (or any descendant) is a Mesh."""
    if prim.IsA(UsdGeom.Mesh):
        return True
    children = prim.GetChildren()
    for child in children:
        if IsObjXform(child):
            return True
    return False


def remove_empty_prims(stage):
    """Remove all empty Xform prims from the stage."""
    all_prims = [prim for prim in stage.Traverse()
                 if prim.IsA(UsdGeom.Xform) and prim.GetPath() != "/World"]
    all_prims.sort(key=lambda x: len(x.GetPath().pathString.split("/")), reverse=True)
    for prim in all_prims:
        if IsEmpty(prim):
            stage.RemovePrim(prim.GetPath())


# ===========================================
# USD Mesh Parsing
# ===========================================

def recursive_parse_new(prim):
    """
    Recursively parse all Mesh prims and return combined points, faceVertexCounts, faceVertexIndices.

    Returns:
        tuple: (points_total, faceVertexCounts_total, faceVertexIndices_total)
    """
    points_total = []
    faceVertexCounts_total = []
    faceVertexIndices_total = []

    if prim.IsA(UsdGeom.Mesh):
        prim_imageable = UsdGeom.Imageable(prim)
        xform_world_transform = np.array(
            prim_imageable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        )

        points = prim.GetAttribute("points").Get()
        faceVertexCounts = prim.GetAttribute("faceVertexCounts").Get()
        faceVertexIndices = prim.GetAttribute("faceVertexIndices").Get()
        faceVertexCounts = to_list(faceVertexCounts)
        faceVertexIndices = to_list(faceVertexIndices)

        if points is not None:
            points = to_list(points)
            points = np.array(points)
            ones = np.ones((points.shape[0], 1))
            points_h = np.hstack([points, ones])
            points_transformed_h = np.dot(points_h, xform_world_transform)
            points_transformed = points_transformed_h[:, :3] / points_transformed_h[:, 3][:, np.newaxis]
            points = points_transformed

            if np.isnan(points).any():
                nan_mask = np.isnan(points).any(axis=1)
                valid_points_mask = ~nan_mask
                points_clean = points[valid_points_mask].tolist()
                faceVertexIndices = np.array(faceVertexIndices).reshape(-1, 3)
                old_to_new_indices = np.full(points.shape[0], -1)
                old_to_new_indices[valid_points_mask] = np.arange(np.sum(valid_points_mask))
                valid_faces_mask = np.all(old_to_new_indices[faceVertexIndices] != -1, axis=1)
                faceVertexIndices_clean = old_to_new_indices[faceVertexIndices[valid_faces_mask]].flatten().tolist()
                faceVertexCounts_clean = np.array(faceVertexCounts)[valid_faces_mask].tolist()
                base_num = len(points_total)
                faceVertexIndices_total.extend((base_num + np.array(faceVertexIndices_clean)).tolist())
                faceVertexCounts_total.extend(faceVertexCounts_clean)
                points_total.extend(points_clean)
            else:
                base_num = len(points_total)
                faceVertexIndices = np.array(faceVertexIndices)
                faceVertexIndices_total.extend((base_num + faceVertexIndices).tolist())
                faceVertexCounts_total.extend(faceVertexCounts)
                points_total.extend(points)

    children = prim.GetChildren()
    for child in children:
        child_points, child_faceVertexCounts, child_faceVertexIndices = recursive_parse_new(child)
        base_num = len(points_total)
        child_faceVertexIndices = np.array(child_faceVertexIndices)
        faceVertexIndices_total.extend((base_num + child_faceVertexIndices).tolist())
        faceVertexCounts_total.extend(child_faceVertexCounts)
        points_total.extend(child_points)

    return points_total, faceVertexCounts_total, faceVertexIndices_total


def get_mesh_from_points_and_faces(points, faceVertexCounts, faceVertexIndices):
    """Build an Open3D TriangleMesh from points and face data."""
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(points)
    triangles = []
    idx = 0
    for count in faceVertexCounts:
        if count == 3:
            triangles.append(faceVertexIndices[idx: idx + 3])
        idx += count
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    mesh.compute_vertex_normals()
    return mesh


def sample_points_from_mesh(mesh, resolution=0.05):
    """Sample points uniformly from mesh surface based on area and resolution."""
    try:
        mesh_area = mesh.get_surface_area()
        num_points = int(mesh_area / resolution ** 2)
        pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    except Exception:
        return o3d.geometry.PointCloud()
    return pcd


def get_all_prim(world_prim):
    """Get all mesh/object prims under world_prim."""
    prims_all = []
    for p in world_prim.GetAllChildren():
        if p.IsA(UsdGeom.Scope):
            prims = get_all_prim(p)
            prims_all.extend(prims)
        if 'HDR' in p.GetName():
            continue
        if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Xform) and not IsEmpty(p) and IsObjXform(p):
            prims_all.append(p)
    return prims_all


def sample_points_from_prim(prim, scaling_factor=0.001, resolution=0.05):
    """Sample points from a single prim."""
    points, faceVertexCounts, faceVertexIndices = recursive_parse_new(prim)
    mesh = get_mesh_from_points_and_faces(points, faceVertexCounts, faceVertexIndices)
    mesh.vertices = o3d.utility.Vector3dVector(np.array(mesh.vertices) * scaling_factor)
    pcd = sample_points_from_mesh(mesh, resolution)
    return np.asarray(pcd.points), mesh


def convert_usd_to_points(stage, scale=1000.0, resolution=0.05, output_dir="", root_path=None):
    """
    Convert a USD stage to a point cloud.

    Args:
        stage: USD stage
        scale: Scaling factor (metersPerUnit)
        resolution: Point cloud resolution
        output_dir: Optional directory for debug output
        root_path: Optional USD root path override

    Returns:
        o3d.geometry.PointCloud
    """
    remove_empty_prims(stage)

    if root_path:
        world_prim = stage.GetPrimAtPath(root_path)
        if not world_prim.IsValid():
            raise ValueError(f"Invalid root path: {root_path}")
    else:
        possible_paths = ["/World/scene", "/World", "/Root", "/"]
        world_prim = None
        for path in possible_paths:
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                print(f"Using scene root: {path}")
                world_prim = prim
                break
        if world_prim is None:
            raise ValueError(f"Could not find valid scene root. Tried: {possible_paths}")

    prims_all = get_all_prim(world_prim)

    if len(prims_all) == 0:
        raise ValueError(f"No mesh prims found under {world_prim.GetPath()}")

    print(f"Found {len(prims_all)} prims to process")

    pcs_all = []
    for prim in tqdm(prims_all, desc="Processing Prims"):
        try:
            pcs, mesh = sample_points_from_prim(prim, scale, resolution)
            if len(pcs) > 0:
                pcs_all.append(pcs)
        except Exception as e:
            print(f"[WARNING] Failed to process {prim.GetPath()}: {e}")

    if len(pcs_all) == 0:
        raise ValueError("No points were generated from any prims")

    pcs_all = np.concatenate(pcs_all, axis=0)
    scene_pcd = o3d.geometry.PointCloud()
    scene_pcd.points = o3d.utility.Vector3dVector(pcs_all)
    scene_pcd.colors = o3d.utility.Vector3dVector(np.ones_like(pcs_all) * 0.4)
    print(f"down sample")
    scene_pcd = scene_pcd.voxel_down_sample(resolution)

    if output_dir:
        o3d.io.write_point_cloud(os.path.join(output_dir, "scene_debug.ply"), scene_pcd)

    return scene_pcd


# ===========================================
# Point Cloud Coloring
# ===========================================

def color_pointcloud_gradient(pcd, colormap='jet'):
    """Color point cloud based on height (Z coordinate)."""
    import matplotlib.pyplot as plt

    points = np.array(pcd.points)
    z_values = points[:, 2]

    z_min = np.min(z_values)
    z_max = np.max(z_values)

    if z_max == z_min:
        z_normalized = np.ones_like(z_values) * 0.5
    else:
        z_normalized = (z_values - z_min) / (z_max - z_min)

    cmap = plt.get_cmap(colormap)
    colors = cmap(z_normalized)[:, :3]

    colored_pcd = o3d.geometry.PointCloud()
    colored_pcd.points = pcd.points
    colored_pcd.colors = o3d.utility.Vector3dVector(colors)

    return colored_pcd


# ===========================================
# 2D Floor ESDF
# ===========================================

def build_floor_2d_esdf_pointcloud(
    scene_pcd, floor_z=0.0, floor_eps=0.02,
    obstacle_height=0.1, ceiling_height=2.0,
    resolution=0.025, max_dist=1.0, obstacle_voxel=0.05,
):
    """
    Build a 2D floor point cloud with obstacle projection and distance-to-obstacle coloring.
    """
    points = np.asarray(scene_pcd.points)
    if points.size == 0:
        return o3d.geometry.PointCloud()

    floor_mask = np.abs(points[:, 2] - floor_z) <= floor_eps
    obstacle_mask = points[:, 2] > (floor_z + obstacle_height)
    if ceiling_height is not None:
        obstacle_mask = obstacle_mask & (points[:, 2] < (floor_z + ceiling_height))

    floor_pcd = scene_pcd.select_by_index(np.where(floor_mask)[0])
    if resolution and resolution > 0:
        floor_pcd = floor_pcd.voxel_down_sample(voxel_size=resolution)
    floor_points = np.asarray(floor_pcd.points)
    if floor_points.size == 0:
        return o3d.geometry.PointCloud()

    floor_points = floor_points.copy()
    floor_points[:, 2] = floor_z

    obstacle_pcd = scene_pcd.select_by_index(np.where(obstacle_mask)[0])
    if len(obstacle_pcd.points) > 0 and obstacle_voxel and obstacle_voxel > 0:
        obstacle_pcd = obstacle_pcd.voxel_down_sample(voxel_size=obstacle_voxel)
    obstacle_points = np.asarray(obstacle_pcd.points)

    obstacle_xy = np.empty((0, 2), dtype=np.float64)
    obstacle_proj_points = np.empty((0, 3), dtype=np.float64)
    if obstacle_points.size > 0:
        obstacle_xy = obstacle_points[:, :2].astype(np.float64, copy=False)
        obstacle_proj_points = obstacle_points.copy()
        obstacle_proj_points[:, 2] = floor_z

    floor_xy = floor_points[:, :2].astype(np.float64, copy=False)
    if obstacle_xy.shape[0] == 0:
        distances = np.ones((floor_xy.shape[0],), dtype=np.float64) * max_dist
    else:
        from scipy.spatial import cKDTree
        tree = cKDTree(obstacle_xy)
        distances, _ = tree.query(floor_xy, k=1)

    if max_dist is None or max_dist <= 0:
        max_dist = float(np.percentile(distances, 95)) if distances.size > 0 else 1.0
        max_dist = max(max_dist, 1e-6)
    d = np.clip(distances / max_dist, 0.0, 1.0)

    near = np.array([1.0, 0.2, 0.2], dtype=np.float64)
    far = np.array([0.2, 0.2, 1.0], dtype=np.float64)
    floor_colors = near[None, :] * (1.0 - d[:, None]) + far[None, :] * d[:, None]

    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(floor_points)
    out_pcd.colors = o3d.utility.Vector3dVector(floor_colors)

    if obstacle_proj_points.shape[0] > 0:
        pcd_obs = o3d.geometry.PointCloud()
        pcd_obs.points = o3d.utility.Vector3dVector(obstacle_proj_points)
        obs_colors = np.tile([0.0, 0.0, 1.0], (obstacle_proj_points.shape[0], 1))
        pcd_obs.colors = o3d.utility.Vector3dVector(obs_colors)
        out_pcd = out_pcd + pcd_obs

    return out_pcd


# ===========================================
# Trajectory Processing
# ===========================================

def interpolate_waypoints(waypoints, step_size=0.02):
    """
    Interpolate waypoints to create dense path points.

    Args:
        waypoints: Array of shape (N, 3) or (N, 2) with [x, y, heading] or [x, y]
        step_size: Interpolation step size in meters

    Returns:
        Dense waypoints array (M, 3)
    """
    if len(waypoints) < 2:
        return np.array(waypoints)

    if waypoints.shape[1] == 2:
        waypoints = np.column_stack([waypoints, np.zeros(len(waypoints))])

    dense_points = []

    for i in range(len(waypoints) - 1):
        p1 = np.array(waypoints[i][:2])
        p2 = np.array(waypoints[i + 1][:2])

        dist = np.linalg.norm(p2 - p1)

        if dist < 1e-6:
            dense_points.append([p1[0], p1[1], waypoints[i][2] if len(waypoints[i]) > 2 else 0])
            continue

        num_steps = max(2, int(dist / step_size))

        xs = np.linspace(p1[0], p2[0], num_steps)
        ys = np.linspace(p1[1], p2[1], num_steps)

        if len(waypoints[i]) > 2 and len(waypoints[i + 1]) > 2:
            headings = np.linspace(waypoints[i][2], waypoints[i + 1][2], num_steps)
        else:
            headings = np.zeros(num_steps)

        for x, y, h in zip(xs, ys, headings):
            dense_points.append([x, y, h])

    last_p = waypoints[-1]
    dense_points.append([last_p[0], last_p[1], last_p[2] if len(last_p) > 2 else 0])

    return np.array(dense_points)


def extract_trajectory_from_parquet(parquet_path):
    """
    Extract robot trajectory from parquet file.

    Args:
        parquet_path: Path to episode parquet file

    Returns:
        Array of shape (N, 3) with [x, y, heading] or None if not found
    """
    try:
        import pandas as pd

        df = pd.read_parquet(parquet_path)

        position_columns = []
        heading_columns = []

        # 格式1: observation.state 是 [x, y, yaw] 数组列
        if 'observation.state' in df.columns:
            states = df['observation.state'].values
            trajectory_with_heading = np.array([s if isinstance(s, (list, np.ndarray)) else [0,0,0] for s in states])
            if trajectory_with_heading.shape[1] >= 3:
                valid_mask = ~np.isnan(trajectory_with_heading.astype(float)).any(axis=1)
                trajectory_with_heading = trajectory_with_heading[valid_mask]
                print(f"    [INFO] Extracted {len(trajectory_with_heading)} trajectory points from observation.state")
                return trajectory_with_heading[:, :3]

        # 格式2: 分离的 x, y 列
        if 'observation.state.x' in df.columns and 'observation.state.y' in df.columns:
            position_columns = ['observation.state.x', 'observation.state.y']
            heading_columns = ['observation.state.heading'] if 'observation.state.heading' in df.columns else []
        elif 'x' in df.columns and 'y' in df.columns:
            position_columns = ['x', 'y']
            heading_columns = ['heading'] if 'heading' in df.columns else []
        elif 'pos_x' in df.columns and 'pos_y' in df.columns:
            position_columns = ['pos_x', 'pos_y']
            heading_columns = ['heading', 'orientation', 'yaw'] if any(
                c in df.columns for c in ['heading', 'orientation', 'yaw']
            ) else []
        else:
            print(f"    [WARNING] Could not find position columns in parquet")
            return None

        trajectory = df[position_columns].values
        heading = df[heading_columns[0]].values if heading_columns else np.zeros(len(trajectory))

        trajectory_with_heading = np.column_stack([trajectory, heading])

        valid_mask = ~np.isnan(trajectory_with_heading).any(axis=1)
        trajectory_with_heading = trajectory_with_heading[valid_mask]

        print(f"    [INFO] Extracted {len(trajectory_with_heading)} trajectory points from parquet")
        return trajectory_with_heading

    except Exception as e:
        print(f"    [WARNING] Failed to extract trajectory from parquet: {e}")
        return None


def load_waypoints_file(collection_dir, trajectory_idx, episode_idx):
    """
    Load waypoints file for a specific episode.

    Args:
        collection_dir: Path to collection directory
        trajectory_idx: Trajectory index
        episode_idx: Episode index

    Returns:
        Dictionary with waypoints data or None
    """
    waypoints_dir = os.path.join(collection_dir, 'waypoints')

    if not os.path.exists(waypoints_dir):
        return None

    patterns = [
        f"episode_{episode_idx:06d}_waypoints.json",
        f"episode_{episode_idx:04d}_waypoints.json",
        f"episode_{episode_idx:d}_waypoints.json",
    ]

    for pattern in patterns:
        filepath = os.path.join(waypoints_dir, pattern)
        if os.path.exists(filepath):
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                print(f"    [INFO] Loaded waypoints from {pattern}")
                return data
            except Exception as e:
                print(f"    [WARNING] Failed to load {pattern}: {e}")
                continue

    return None


def add_trajectory_to_pointcloud(pcd_original, trajectory, path_height=1.0,
                                 path_color=[1, 0, 0], step_size=0.02,
                                 label="trajectory"):
    """
    Add a trajectory path to point cloud.

    Args:
        pcd_original: Original point cloud
        trajectory: Array of shape (N, 2) or (N, 3)
        path_height: Height for path points
        path_color: RGB color [r, g, b]
        step_size: Interpolation step size
        label: Label for the trajectory

    Returns:
        Tuple of (combined point cloud, number of dense points added)
    """
    if trajectory is None or len(trajectory) == 0:
        return pcd_original, 0

    dense_points = interpolate_waypoints(trajectory, step_size=step_size)
    dense_points[:, 2] = path_height

    pcd_path = o3d.geometry.PointCloud()
    pcd_path.points = o3d.utility.Vector3dVector(dense_points[:, :3])

    colors = np.tile(path_color, (len(dense_points), 1))
    pcd_path.colors = o3d.utility.Vector3dVector(colors)

    pcd_combined = pcd_original + pcd_path

    return pcd_combined, len(dense_points)


# ===========================================
# Main Conversion Function
# ===========================================

def convert_usd_to_colored_ply_with_trajectory(usd_file, output_ply_path,
                                                parquet_path=None, waypoints_data=None,
                                                resolution=0.025, colormap='jet',
                                                root_path=None,
                                                show_planned_trajectory=True,
                                                show_actual_trajectory=True,
                                                path_height=1.0,
                                                floor_esdf_2d=False,
                                                floor_z=0.0, floor_eps=0.02,
                                                obstacle_height=0.1, max_dist=1.0):
    """
    Convert USD to PLY with trajectory visualization.

    Args:
        usd_file: Path to USD file
        output_ply_path: Path to output PLY
        parquet_path: Path to parquet file (for actual trajectory)
        waypoints_data: Waypoints dictionary (for planned trajectory)
        resolution: Point cloud resolution
        colormap: Color colormap
        root_path: USD root path
        show_planned_trajectory: Show planned waypoints
        show_actual_trajectory: Show actual trajectory from parquet
        path_height: Height for trajectory paths
        floor_esdf_2d: Generate 2D floor ESDF instead of 3D
        floor_z, floor_eps, obstacle_height, max_dist: Floor ESDF params

    Returns:
        Tuple of (success, message, point_count)
    """
    try:
        stage = Usd.Stage.Open(usd_file)
        if not stage:
            return False, f"Failed to open USD file: {usd_file}", 0

        meters_per_unit = stage.GetMetadata('metersPerUnit')
        if meters_per_unit is None:
            meters_per_unit = 1.0

        scene_pcd = convert_usd_to_points(
            stage, scale=meters_per_unit,
            resolution=resolution,
            output_dir=os.path.dirname(output_ply_path),
            root_path=root_path
        )

        debug_file = os.path.join(os.path.dirname(output_ply_path), "scene_debug.ply")
        if os.path.exists(debug_file):
            os.remove(debug_file)

        if floor_esdf_2d:
            colored_pcd = build_floor_2d_esdf_pointcloud(
                scene_pcd,
                floor_z=floor_z, floor_eps=floor_eps,
                obstacle_height=obstacle_height,
                resolution=resolution, max_dist=max_dist,
            )
        else:
            colored_pcd = color_pointcloud_gradient(scene_pcd, colormap)

        trajectory_info = []

        if show_planned_trajectory and waypoints_data and 'waypoints' in waypoints_data:
            waypoints = np.array(waypoints_data['waypoints'])
            print(f"    [INFO] Adding planned trajectory ({len(waypoints)} waypoints)")
            colored_pcd, planned_points = add_trajectory_to_pointcloud(
                colored_pcd, waypoints,
                path_height=(floor_z + 0.02) if floor_esdf_2d else path_height,
                path_color=[0, 0, 0],
                step_size=0.02, label="planned"
            )
            trajectory_info.append(f"Planned: {planned_points} points (black)")

        if show_actual_trajectory and parquet_path:
            actual_trajectory = extract_trajectory_from_parquet(parquet_path)
            if actual_trajectory is not None:
                print(f"    [INFO] Adding actual trajectory ({len(actual_trajectory)} points)")
                colored_pcd, actual_points = add_trajectory_to_pointcloud(
                    colored_pcd, actual_trajectory,
                    path_height=(floor_z + 0.03) if floor_esdf_2d else (path_height + 0.1),
                    path_color=[0, 0, 0],
                    step_size=0.02, label="actual"
                )
                trajectory_info.append(f"Actual: {actual_points} points (black)")

        o3d.io.write_point_cloud(output_ply_path, colored_pcd)

        point_count = len(colored_pcd.points)
        traj_str = ", ".join(trajectory_info) if trajectory_info else "No trajectories"

        return True, f"Successfully converted {point_count} points. {traj_str}", point_count

    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        return False, error_msg, 0


# ===========================================
# Batch Processing
# ===========================================

def find_trajectory_dirs(collection_dir):
    """Find all trajectory directories."""
    trajectory_dirs = []
    for item in os.listdir(collection_dir):
        item_path = os.path.join(collection_dir, item)
        if os.path.isdir(item_path) and item.startswith('trajectory_'):
            trajectory_dirs.append(item_path)
    return sorted(trajectory_dirs)


def find_episode_parquet_files(trajectory_dir):
    """Find all episode parquet files (supports chunk directory structure)."""
    parquet_files = []
    data_dir = os.path.join(trajectory_dir, 'data')
    if not os.path.exists(data_dir):
        return parquet_files

    chunk_dirs = [d for d in os.listdir(data_dir)
                  if os.path.isdir(os.path.join(data_dir, d)) and d.startswith('chunk-')]

    if chunk_dirs:
        for chunk_dir in sorted(chunk_dirs):
            chunk_path = os.path.join(data_dir, chunk_dir)
            for file in os.listdir(chunk_path):
                if file.endswith('.parquet'):
                    episode_name = file.replace('.parquet', '')
                    try:
                        episode_idx = int(episode_name.split('_')[-1])
                    except ValueError:
                        episode_idx = None
                    parquet_path = os.path.join(chunk_path, file)
                    parquet_files.append((parquet_path, episode_name, episode_idx))
    else:
        for file in os.listdir(data_dir):
            if file.endswith('.parquet'):
                episode_name = file.replace('.parquet', '')
                try:
                    episode_idx = int(episode_name.split('_')[-1])
                except ValueError:
                    episode_idx = None
                parquet_path = os.path.join(data_dir, file)
                parquet_files.append((parquet_path, episode_name, episode_idx))

    return sorted(parquet_files, key=lambda x: x[2] if x[2] is not None else 0)
