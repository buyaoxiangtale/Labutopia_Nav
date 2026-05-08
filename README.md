<!--
<div align="center">
  <img src="images/logo.png" alt="Logo" width="180">
</div>
-->

# [NeurIPS 2025] LabUtopia: High-Fidelity Simulation and Hierarchical Benchmark for Scientific Embodied Agents

<div align="center">

[![Paper](https://img.shields.io/badge/📄_Paper-arXiv-red.svg)](https://arxiv.org/pdf/2505.22634v1.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2505.22634-b31b1b.svg)](https://arxiv.org/abs/2505.22634)
[![Website](https://img.shields.io/badge/🌐_Website-LabUtopia-blue.svg)](https://rui-li023.github.io/labutopia-site/)
[![Dataset](https://img.shields.io/badge/HuggingFace-Dataset-orange?logo=huggingface)](https://huggingface.co/datasets/Ruinwalker/Labutopia-Dataset)

</div>

<!--
<div align="center">
  <img src="images/teaser.png" alt="LabUtopia Teaser" width="80%">
</div>
-->

[中文版 README](README_CN.md) | [English README](README.md)

## System Requirements
- NVIDIA GPU with CUDA support (RTX series recommended, Isaac Sim does not support A100/A800)
- Ubuntu 24.04 (tested version)
- conda
- Python 3.11
- Isaac Sim 5.1

## 🛠️ Installation

### 1. Code Download

Download the code and pull scene assets:

```bash
git clone https://github.com/Rui-li023/LabUtopia.git
sudo apt install git-lfs 
git lfs pull
```

### 2. Environment Creation
Create and activate a new conda environment:
```bash
conda create -n labutopia python=3.11 -y
conda activate labutopia
```

### 3. Dependencies Installation
Install required packages:
```bash
# Install PyTorch
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu126

# Install Isaac Sim
pip install isaacsim[all,extscache]==5.1.0 --extra-index-url https://pypi.nvidia.com

# Install other dependencies
pip install -r requirements.txt

# Run script to setup .vscode/settings.json
python -m isaacsim --generate-vscode-settings
```

## Code Structure

```
LabSim/
├── assets/                # Resource files directory
│   ├── chemistry_lab/     # Chemistry lab scene resources
│   ├── fetch/             # Fetch robot resources
│   ├── navigation/        # Navigation task resources
│   └── robots/            # Robot model resources
├── config/                # Configuration files directory
│   ├── level1_*.yaml    # Level 1 basic task configs
│   ├── level2_*.yaml    # Level 2 combined task configs
│   ├── level3_*.yaml    # Level 3 generalization task configs
│   ├── level4_*.yaml    # Level 4 long sequence task configs
│   ├── level5_*.yaml    # Level 5 navigation task configs
│   └── navigation/       # Navigation specific configs
├── controllers/         # Controller implementations
│   ├── atomic_actions/  # Basic action controllers
│   ├── inference_engines/ # Inference engine implementations
│   └── robot_controllers/ # Robot controllers
├── data_collectors/     # Data collector implementations
├── factories/           # Factory class implementations
├── policy/            # Policy model implementations
├── tasks/             # Task definition implementations
├── tests/            # Test code
├── utils/            # Utility functions
└── scripts/          # Data processing scripts
    ├── generate_pointclouds.py      # Point cloud generation
    ├── merge_dataset.py             # Dataset merging
    └── convert_labsim_data_to_lerobot.py  # Format conversion
```

### Design Philosophy
1. Modular structure for better code organization and maintainability
2. Scene state and observation data acquisition (including camera images, robot states, and scene object states) are handled in tasks
3. Robot control and task success condition checking are handled in controllers

## 🚀 Navigation Task Complete Workflow

This section provides a comprehensive guide for navigation tasks, including data collection, point cloud generation, and obstacle map generation.

### 1. Data Collection

Data collection is the foundation for training navigation models. LabUtopia supports comprehensive data collection with Parquet format storage.

#### 1.1 Configuration File Setup

Navigation task configurations are located in `config/` directory with the prefix `level5_Navigation_`. Key configuration files include:

**Recommended Configuration:**
- `level5_Navigation_parquet.yaml` - Full-featured Parquet format data collection
- `level5_Navigation_smooth.yaml` - Smooth trajectory collection
- `level5_Navigation_velocity_demo.yaml` - Velocity-based control demo

**Key Configuration Parameters:**

```yaml
# Basic configuration
name: level5_Navigation_parquet           # Task name
task_type: "navigation_task_test_weizi"   # Task type
controller_type: "navigation_parquet"     # Controller type
mode: "collect"                           # Collection mode

# Scene configuration
usd_path: "assets/navigation_lab/navigation_lab_01/lab.usd"  # Scene file path

# Task parameters
task:
  max_steps: 4000                         # Maximum steps per episode
  navigation_config_path: "config/navigation/navigation_assets_1_4.yaml"
  
  # Navigation goal pairs (start → end)
  goal_pairs:
    - start: [2.2, 7.11, 0.0]            # Start position [x, y, yaw]
      end: [5.5, 6.26, 0.0]              # Goal position [x, y, yaw]
    - start: [5.5, 6.26, 0.0]
      end: [6.485, 4.5, 4.71238898038469]
  
  # Motion constraints
  max_linear_speed: 0.6                   # Maximum linear speed (m/s)
  max_angular_speed: 1.5                  # Maximum angular speed (rad/s)
  position_threshold: 0.08                # Position success threshold (m)
  angle_threshold: 0.1                    # Angle success threshold (rad)

# Camera configuration
cameras:
  - prim_path: "/World/Ridgebase/base_link/Camera_02"
    name: "observation"
    resolution: [256, 256]                # Image resolution
    image_type: "rgb+depth"               # Collect both RGB and depth
    clipping_range: [0.1, 10.0]          # Near/far clipping planes

# Robot configuration
robot:
  type: "ridgebase"                       # Robot type
  position: [0.0, 0.0, 0.0]             # Initial robot position

# Dataset configuration (Parquet format)
dataset:
  type: "parquet_format"                  # Use Parquet format
  chunk_size: 1000                        # Episodes per chunk
  
  # Video and image saving
  save_videos: true                       # Save MP4 videos
  save_images: true                       # Save single frame images
  
  video:
    rgb_codec: "mp4v"
    rgb_fps: 30
    depth_codec: "mp4v"
    depth_fps: 30
    depth_colormap: "jet"                 # jet/viridis/gray
  
  image:
    rgb_format: "jpg"                     # jpg or png
    rgb_quality: 95                       # JPEG quality (1-100)
    depth_format: "png"                   # PNG format for depth
    depth_normalize: true                 # Normalize depth to 0-255
    depth_colormap: "jet"                 # Depth visualization colormap

# Data collector configuration
collector:
  type: "parquet_format"                  # Parquet format collector

# Collection limits
max_episodes: 100                         # Maximum episodes to collect
```

#### 1.2 Navigation Assets Configuration

Create or modify navigation assets configuration in `config/navigation/`:

```yaml
# config/navigation/navigation_assets_custom.yaml
assets:
- name: "lab_3"
  barrier_image_path: "assets/navigation_lab/navigation_lab_01/barrier.png"
  scene_asset_path: "assets/navigation_lab/navigation_lab_01/lab.usd"
  scene_scale: [1.0, 1.0, 1.0]
  offset_radius: 0.6                      # Obstacle offset radius
  x_bounds: [0, 9]                        # Navigation area X bounds
  y_bounds: [0, 9]                        # Navigation area Y bounds
```

#### 1.3 Running Data Collection

**Basic Usage:**
```bash
# Activate conda environment
conda activate labutopia

# Run data collection with default configuration
python main.py --config-name level5_Navigation_parquet

# Run in headless mode (no GUI)
python main.py --config-name level5_Navigation_parquet --headless

# Run without video generation (faster)
python main.py --config-name level5_Navigation_parquet --no-video
```

**Advanced Usage:**
```bash
# Custom configuration file
python main.py --config-name level5_Navigation_parquet \
    --config-dir config

# Override specific parameters
python main.py --config-name level5_Navigation_parquet \
    max_episodes=50 \
    task.max_steps=2000
```

#### 1.4 Output Structure

Collected data will be organized as follows:

```
outputs/collect/
└── 2026.04.27/
    └── 22.30.25_level5_Navigation_parquet/
        ├── config.yaml                           # Configuration snapshot
        ├── trajectory_000000/                    # Episode 0
        │   ├── data/
        │   │   └── chunk-000/
        │   │       ├── episode_000000.parquet    # Episode data
        │   │       ├── episode_000000_waypoints.json  # Waypoints
        │   │       ├── episode_000000.ply        # Point cloud (if generated)
        │   │       ├── rgb/                      # RGB images
        │   │       └── depth/                    # Depth images
        │   └── videos/
        │       ├── rgb.mp4                       # RGB video
        │       └── depth.mp4                     # Depth video
        ├── trajectory_000001/                    # Episode 1
        └── ...
```

**Data Format:**
- **Parquet files**: Contain structured data including observations, actions, robot states
- **Waypoints JSON**: Navigation waypoints and metadata
- **Images/Video**: Visual observations from cameras
- **PLY files**: 3D point cloud scenes (if generated)

---

### 2. Point Cloud Generation

Generate colored 3D point clouds from USD scene files with trajectory visualization.

#### 2.1 Script Overview

The `generate_pointclouds.py` script converts USD scene files to PLY format point clouds with:
- **Scene geometry**: Colored point cloud from USD models
- **Planned trajectory**: Waypoint path visualization
- **Actual trajectory**: Robot's executed path from collected data
- **Floor ESDF**: 2D Euclidean Signed Distance Field for obstacles

#### 2.2 Basic Usage

**Batch Mode (Process Entire Collection):**
```bash
# Activate environment
conda activate labutopia

# Generate point clouds for all episodes in a collection
python scripts/generate_pointclouds.py \
    --config_path /path/to/collection/config.yaml \
    --base_url /path/to/LabUtopia \
    --overwrite
```

**Example:**
```bash
python scripts/generate_pointclouds.py \
    --config_path outputs/collect/2026.04.27/22.30.25_level5_Navigation_parquet/config.yaml \
    --base_url /home/pjlab/fbh/LabUtopia \
    --overwrite
```

**Single USD Mode:**
```bash
python scripts/generate_pointclouds.py \
    --usd_file /path/to/scene.usd \
    --output_ply /path/to/output.ply \
    --parquet_path /path/to/episode.parquet \
    --waypoints_json /path/to/waypoints.json
```

#### 2.3 Advanced Options

**Trajectory Visualization:**
```bash
# Show both planned and actual trajectories (default)
python scripts/generate_pointclouds.py \
    --config_path outputs/collect/xxx/config.yaml \
    --base_url /path/to/LabUtopia \
    --show_planned_trajectory \
    --show_actual_trajectory \
    --path_height 1.0                          # Trajectory height in meters
```

**Point Cloud Resolution:**
```bash
# High resolution (smaller voxel size)
python scripts/generate_pointclouds.py \
    --config_path outputs/collect/xxx/config.yaml \
    --base_url /path/to/LabUtopia \
    --resolution 0.01                          # 1cm resolution

# Low resolution (larger voxel size, faster)
python scripts/generate_pointclouds.py \
    --config_path outputs/collect/xxx/config.yaml \
    --base_url /path/to/LabUtopia \
    --resolution 0.05                          # 5cm resolution
```

**Colormap Selection:**
```bash
# Use different colormaps for depth visualization
python scripts/generate_pointclouds.py \
    --config_path outputs/collect/xxx/config.yaml \
    --base_url /path/to/LabUtopia \
    --colormap jet                              # Options: jet, viridis, gray
```

#### 2.4 Floor ESDF 2D Generation

Generate 2D Euclidean Signed Distance Field maps for obstacle detection:

```bash
# Generate point clouds with floor ESDF
python scripts/generate_pointclouds.py \
    --config_path outputs/collect/xxx/config.yaml \
    --base_url /path/to/LabUtopia \
    --floor_esdf_2d \
    --floor_z 0.0                              # Floor Z height
    --floor_eps 0.02                           # Floor tolerance
    --obstacle_height 0.1                      # Obstacle height threshold
    --max_dist 1.0                             # Maximum ESDF distance
```

**ESDF Parameters:**
- `--floor_z`: Z coordinate of the floor plane (default: 0.0)
- `--floor_eps`: Tolerance for floor point detection (default: 0.02m)
- `--obstacle_height`: Minimum height for obstacle detection (default: 0.1m)
- `--max_dist`: Maximum distance for ESDF computation (default: 1.0m)

#### 2.5 Output Format

**Generated PLY Files:**
```
trajectory_000000/data/chunk-000/
├── episode_000000.parquet                    # Original episode data
├── episode_000000_waypoints.json             # Waypoint data
├── episode_000000.ply                        # Generated point cloud
└── ...
```

**PLY File Contents:**
- **Scene points**: Colored 3D points from USD geometry (~300K points)
- **Planned trajectory**: Black colored points showing waypoint path
- **Actual trajectory**: Black colored points showing executed robot path
- **ESDF overlay**: Distance-based coloring if floor_esdf_2d enabled

**Point Cloud Statistics:**
- Average points per episode: ~300,000
- File size: ~5-10 MB per episode
- Format: PLY (Polygon File Format)
- Visualization: CloudCompare, MeshLab, or custom tools

---

### 3. Obstacle Map Generation

LabUtopia supports automatic generation of obstacle maps through the point cloud pipeline.

#### 3.1 ESDF (Euclidean Signed Distance Field)

ESDF maps provide distance information to obstacles for path planning and collision avoidance.

**Generation Methods:**

**Method 1: During Point Cloud Generation**
```bash
python scripts/generate_pointclouds.py \
    --config_path outputs/collect/xxx/config.yaml \
    --base_url /path/to/LabUtopia \
    --floor_esdf_2d \
    --floor_z 0.0 \
    --obstacle_height 0.1 \
    --max_dist 2.0                              # 2m ESDF range
```

**Method 2: Using Existing Point Clouds**
```bash
# Process existing PLY files to extract ESDF
python scripts/generate_pointclouds.py \
    --usd_file /path/to/scene.usd \
    --output_ply /path/to/output_with_esdf.ply \
    --floor_esdf_2d \
    --floor_z 0.0 \
    --floor_eps 0.02 \
    --obstacle_height 0.15 \
    --max_dist 1.5
```

#### 3.2 ESDF Parameters Explained

| Parameter | Description | Default | Recommended Range |
|-----------|-------------|---------|-------------------|
| `--floor_z` | Floor plane Z coordinate | 0.0 | -0.1 to 0.1 |
| `--floor_eps` | Floor point detection tolerance | 0.02 | 0.01 to 0.05 |
| `--obstacle_height` | Minimum obstacle height | 0.1 | 0.05 to 0.3 |
| `--max_dist` | Maximum ESDF distance | 1.0 | 0.5 to 5.0 |

**Parameter Tuning Guidelines:**
- **Floor epsilon**: Larger values include more points as floor, smaller values are more precise
- **Obstacle height**: Should be above small floor irregularities but below actual obstacles
- **Max distance**: Larger values provide more navigation information but increase computation time

#### 3.3 Using ESDF Maps

**Load and Visualize:**
```python
import numpy as np
import open3d as o3d

# Load PLY file with ESDF
pcd = o3d.io.read_point_cloud("episode_000000.ply")

# Extract ESDF information
points = np.asarray(pcd.points)
colors = np.asarray(pcd.colors)

# ESDF values are encoded in colors
# You can process them for path planning
```

**Path Planning Integration:**
```python
from your_planner import AStarPlanner

# Load ESDF map
esdf_map = load_esdf_from_ply("episode_000000.ply")

# Create planner
planner = AStarPlanner(esdf_map)

# Plan path
start = (2.2, 7.11)
goal = (5.5, 6.26)
path = planner.plan(start, goal)
```

#### 3.4 Custom Obstacle Maps

For custom obstacle map generation, you can extend the pipeline:

```python
# scripts/generate_custom_obstacle_map.py
from utils.usd_to_pointcloud import convert_usd_to_colored_ply_with_trajectory

# Generate custom obstacle map
convert_usd_to_colored_ply_with_trajectory(
    usd_file="scene.usd",
    output_ply="custom_map.ply",
    resolution=0.02,
    colormap="viridis",
    floor_esdf_2d=True,
    floor_z=0.0,
    floor_eps=0.015,
    obstacle_height=0.12,
    max_dist=2.5,
)
```

---

### 4. Complete Workflow Example

Here's a complete example from data collection to map generation:

```bash
# Step 1: Collect navigation data
conda activate labutopia
python main.py --config-name level5_Navigation_parquet --headless

# Step 2: Generate point clouds with ESDF
python scripts/generate_pointclouds.py \
    --config_path outputs/collect/2026.04.27/22.30.25_level5_Navigation_parquet/config.yaml \
    --base_url /home/pjlab/fbh/LabUtopia \
    --floor_esdf_2d \
    --resolution 0.025 \
    --colormap jet \
    --overwrite

# Step 3: Verify generated data
ls -lh outputs/collect/2026.04.27/22.30.25_level5_Navigation_parquet/*/data/chunk-000/*.ply

# Step 4: Visualize point clouds (optional)
# Using CloudCompare, MeshLab, or Python:
python -c "
import open3d as o3d
pcd = o3d.io.read_point_cloud('outputs/collect/2026.04.27/22.30.25_level5_Navigation_parquet/trajectory_000000/data/chunk-000/episode_000000.ply')
o3d.visualization.draw_geometries([pcd])
"
```

---

### 5. Troubleshooting

#### Common Issues and Solutions

**Issue 1: USD File Not Found**
```
FileNotFoundError: USD file not found: /path/to/scene.usd
```
**Solution:** Update `usd_path` in config.yaml to point to the correct USD file location.

**Issue 2: Low Point Cloud Quality**
**Solution:** Adjust `--resolution` parameter. Smaller values (0.01-0.02) give higher quality but larger files.

**Issue 3: Missing Trajectories in Point Cloud**
**Solution:** Ensure parquet files and waypoints JSON files exist in the trajectory directories.

**Issue 4: ESDF Map Generation Fails**
**Solution:** 
- Check `--floor_z` parameter matches actual floor height
- Adjust `--floor_eps` if floor detection is incorrect
- Verify `--obstacle_height` is appropriate for your scene

**Issue 5: Memory Errors During Processing**
**Solution:** 
- Reduce `--resolution` to decrease point count
- Process trajectories individually instead of batch mode
- Close other applications to free up memory

---

## Usage: Other Tasks

### Training

The training process uses collected data to train robot policy models.

#### 1. Select Training Configuration

There are multiple training configurations in the `policy/config/` folder:

- `train_diffusion_unet_image_workspace.yaml` - Diffusion model training (recommended)
- `train_act_image_workspace.yaml` - ACT model training

#### 2. Modify Training Parameters

Main parameters that need to be adjusted:

```yaml
# Model configuration
policy:
  _target_: policy.policy.diffusion_unet_image_policy.DiffusionUnetImagePolicy
  shape_meta: ${shape_meta}        # Data shape metadata
  
  # Noise scheduler configuration
  noise_scheduler:
    num_train_timesteps: 100       # Training timesteps
    beta_start: 0.0001             # Beta start value
    beta_end: 0.02                 # Beta end value
    beta_schedule: squaredcos_cap_v2  # Beta schedule strategy

  # Observation encoder configuration
  obs_encoder:
    _target_: policy.model.vision.multi_image_obs_encoder.MultiImageObsEncoder
    rgb_model:
      _target_: policy.model.vision.model_getter.get_resnet
      name: resnet18               # Backbone network
    resize_shape: [256, 256]      # Resize shape
    random_crop: False              # Random crop

# Training parameters
training:
  device: "cuda:0"                # Training device
  seed: 42                        # Random seed
  num_epochs: 8000                # Training epochs
  lr: 1.0e-4                      # Learning rate
  batch_size: 64                  # Batch size
  gradient_accumulate_every: 1     # Gradient accumulation steps
  
  # Checkpoint saving
  checkpoint_every: 30             # Save every 30 epochs
  val_every: 10                   # Validate every 10 epochs

# Data loader configuration
dataloader:
  batch_size: 64                  # Batch size
  num_workers: 4                  # Number of workers
  shuffle: True                   # Whether to shuffle data

# Optimizer configuration
optimizer:
  _target_: torch.optim.AdamW
  lr: 1.0e-4                      # Learning rate
  betas: [0.95, 0.999]           # Adam parameters
  weight_decay: 1.0e-6           # Weight decay
```

#### 3. Specify Dataset Location
Modify the corresponding configuration file in the `policy/config/task` folder, change the `dataset_path` parameter to your dataset folder location.

#### 4. Run Training

```bash
# Use diffusion model training
python train.py --config-name=train_diffusion_unet_image_workspace

# Use ACT model training
python train.py --config-name=train_act_image_workspace
```

Training logs and models will be saved in the `outputs/train/date/time_modelname_taskname/` directory.

### Inference

Use trained models for inference testing.

#### 1. Modify Configuration File

Change the mode from `collect` to `infer` in the configuration file and add inference-related configurations:

```yaml
# Basic configuration
mode: "infer"                     # Change to inference mode

# Inference configuration
infer:
  obs_names: {"camera_1_rgb": 'camera_1_rgb', "camera_2_rgb": 'camera_2_rgb'}
  
  # Local inference configuration
  policy_model_path: "outputs/train/2025.03.25/12.43.59_train_act_image_pick_pick_data/checkpoints/latest.ckpt"
  policy_config_path: "outputs/train/2025.03.25/12.43.59_train_act_image_pick_pick_data/.hydra/config.yaml"
  normalizer_path: "outputs/train/2025.03.25/12.43.59_train_act_image_pick_pick_data/checkpoints/normalize.ckpt"
  
  # Remote inference configuration (optional)
  type: "remote"                  # Use remote inference
  host: "101.126.156.90"         # Server address
  port: 56434                     # Server port
  n_obs_steps: 1                  # Observation steps
  timeout: 30                     # Timeout
  max_retries: 3                  # Maximum retries

max_episodes: 50                  # Inference episodes
```

#### 2. Run Inference

```bash
# Use local model inference
python main.py --config-name level1_pick

# Use remote inference
python main.py --config-name level3_PourLiquid
```

Inference results will be saved in the `outputs/infer/date/time_taskname/` directory.

## Use OpenPI

### Installation

Download our modified OpenPI code:

```
git clone https://github.com/Rui-li023/openpi.git
```

### Data Conversion

Convert LabUtopia format data to LeRobot format dataset:

```
python scripts/convert_labsim_data_to_lerobot.py --data_dir outputs/collect/xxx/xxx/dataset --num_processes 8 --fps 60 --repo_name labutopia/level3-pick
```

### Remote Inference

LabUtopia supports using remote servers for model inference.

#### Installation

```
cd openpi/packages/openpi-client
pip install -e . 
```

#### Configuration
Configure the remote inference engine in your config file:

```yaml
infer:
  engine: remote  # Use remote inference engine
  host: "0.0.0.0"  # OpenPI server host
  port: 8080  # OpenPI server port (optional)
  n_obs_steps: 3  # Observation steps
```

#### Usage
The OpenPI client provides simplified WebSocket communication with the remote server:

1. **Initialize**: The client automatically connects to the OpenPI server using WebSocket
2. **Inference**: Sends observation data (images, poses) to the server and receives action predictions
3. **Data Format**: Automatically handles image format conversion and pose data serialization
4. **Error Handling**: Includes fallback mechanisms for failed predictions

#### Server Response Format
The OpenPI server should return actions in one of these formats:
- `{"action": [action_array]}`
- `{"actions": [action_array]}`
- Any dictionary with a key containing "action"

## 🤝 Contributing

We welcome contributions from the community! If you have any questions, suggestions, or ideas for improvements, please feel free to:

- **Open an Issue**: Report bugs, request features, or discuss ideas
- **Submit a Pull Request**: Contribute code improvements, documentation fixes, or new features

Before submitting a PR, please ensure your code follows the project's coding style and passes relevant tests.

Thank you to all contributors for supporting this project! 🙏

## 📚 Citation

```bibtex
@article{li2025labutopia,
  author    = {Li, Rui and Hu, Zixuan and Qu, Wenxi and Zhang, Jinouwen and Yin, Zhenfei and Zhang, Sha and Huang, Xuantuo and Wang, Hanqing and Wang, Tai and Pang, Jiangmiao and Ouyang, Wanli and Bai, Lei and Zuo, Wangmeng and Duan, Ling-Yu and Zhou, Dongzhan and Tang, Shixiang},
  title     = {LabUtopia: High-Fidelity Simulation and Hierarchical Benchmark for Scientific Embodied Agents},
  journal   = {arXiv preprint arXiv:2505.22634},
  year      = {2025},
}
```

## 📄 License
This repository contains both source code and data assets:

- **Code**  
  Released under the [MIT License](./LICENSE).  

- **Data Assets**  
  Released under the [CC BY-NC 4.0 License](https://creativecommons.org/licenses/by-nc/4.0/).  
  Free to use and modify for research and educational purposes **only**.
