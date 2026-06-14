# ROS 2 Robot Arm Simulation with VLA-Based Autonomous Pick and Place

A complete robotic manipulator arm simulation built with ROS 2 Jazzy and Gazebo Harmonic. The system uses a Vision-Language-Action (VLA) model to autonomously pick up a red cube and place it in a target drop zone, driven entirely by natural language task descriptions.

---

## Demo

The arm receives a task like:
> *"pick up the red cube and place it in the yellow drop zone"*

And autonomously:
1. Detects the red cube and drop zone via overhead camera
2. Computes joint angles using analytical inverse kinematics
3. Executes the full pick and place sequence

---

## System Architecture

```
Gazebo Harmonic (simulation)
    │
    ├── Overhead camera → /camera/image_raw
    ├── Red cube + yellow drop zone
    └── 4-DOF arm + 2-finger gripper
            │
ros_gz_bridge (topic translation)
            │
ROS 2 Jazzy control stack
    ├── object_detection_node    — HSV colour detection → 3D positions
    ├── closed_loop_pick_place   — IK solver + pick and place sequencer
    ├── vla_inference_node       — OpenVLA-7B on GPU → joint trajectories
    ├── arm_controller           — JointTrajectoryController
    ├── gripper_controller       — ForwardCommandController
    └── joint_state_broadcaster  — publishes /joint_states at 100Hz
```

---

## Package Structure

```
robo_pro_ws/src/
├── arm_description/          # URDF/xacro robot model
│   └── urdf/arm.urdf.xacro
├── arm_gazebo/               # Gazebo world, launch files, controller config
│   ├── worlds/arm_workspace.sdf
│   ├── launch/sim_bringup.launch.py
│   └── config/ros2_controllers.yaml
├── arm_hardware/             # Low-level nodes (camera, servo, detection, pick+place)
│   └── arm_hardware/
│       ├── camera_node.py
│       ├── servo_controller_node.py
│       ├── gripper_action_server.py
│       ├── object_detection_node.py
│       ├── pick_and_place_node.py
│       └── closed_loop_pick_place.py
├── arm_vla/                  # VLA inference node
│   └── arm_vla/
│       ├── vla_inference_node.py
│       └── task_manager_node.py
├── arm_bringup/              # Top-level launch files
└── arm_moveit_config/        # MoveIt 2 configuration
```

---

## Requirements

### System
- Ubuntu 24.04
- ROS 2 Jazzy Jalisco
- Gazebo Harmonic (gz-sim 8.x)
- NVIDIA GPU with CUDA 12.2+ (8GB+ VRAM recommended)
- Python 3.12

### ROS 2 packages
```bash
sudo apt install -y \
  ros-jazzy-ros-gz \
  ros-jazzy-ros-gz-bridge \
  ros-jazzy-ros-gz-image \
  ros-jazzy-ros-gz-sim \
  ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers \
  ros-jazzy-gz-ros2-control \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-xacro \
  ros-jazzy-cv-bridge \
  ros-jazzy-ros2controlcli
```

### Python packages
```bash
pip3 install \
  torch torchvision --index-url https://download.pytorch.org/whl/cu121 \
  transformers==4.44.0 \
  accelerate==0.33.0 \
  bitsandbytes==0.43.3 \
  "timm>=0.9.10,<1.0.0" \
  opencv-python \
  pillow
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/ahsan-atteque/robo_pro_ws.git
cd robo_pro_ws

# Install ROS dependencies
rosdep install --from-paths src --ignore-src -r -y

# Build
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install

# Source the workspace
source install/setup.bash
```

---

## Usage

### 1. Launch the simulation

```bash
source /opt/ros/jazzy/setup.bash
source ~/robo_pro_ws/install/setup.bash
ros2 launch arm_gazebo sim_bringup.launch.py
```

Wait 10 seconds for Gazebo and RViz2 to fully initialise.

### 2. Load the controllers (Terminal 2)

```bash
source /opt/ros/jazzy/setup.bash && source ~/robo_pro_ws/install/setup.bash
ros2 control load_controller --set-state active arm_controller
ros2 control load_controller --set-state active gripper_controller
```

Verify all three are active:
```bash
ros2 control list_controllers
```

Expected output:
```
gripper_controller      forward_command_controller/ForwardCommandController  active
arm_controller          joint_trajectory_controller/JointTrajectoryController active
joint_state_broadcaster joint_state_broadcaster/JointStateBroadcaster         active
```

### 3. Fix the camera bridge (if camera feed is grey)

```bash
kill $(ps aux | grep image_bridge | grep -v grep | awk '{print $2}') 2>/dev/null
ros2 run ros_gz_image image_bridge /gz/overhead_camera \
  --ros-args -r /gz/overhead_camera:=/camera/image_raw \
  -p use_sim_time:=true &
```

### 4. Run the object detection node (Terminal 3)

```bash
ros2 run arm_hardware object_detection_node
```

You should see detections like:
```
[object_detection_node]: RED CUBE detected at pixel (319,118) → 3D (-0.001, -0.139, 0.633)m
[object_detection_node]: DROP ZONE detected at pixel (231,388) → 3D (-0.139, 0.231, 0.863)m
```

---

## Running Modes

### Mode 1 — Hardcoded pick and place sequence

Runs a fixed 11-step sequence. Good for testing arm movement.

```bash
ros2 run arm_hardware pick_and_place_node
```

### Mode 2 — Closed-loop pick and place (vision + IK)

Uses live camera detections and analytical IK to compute joint angles automatically.

```bash
ros2 run arm_hardware closed_loop_pick_place
```

### Mode 3 — VLA-driven (natural language control)

Loads OpenVLA-7B on GPU and drives the arm from a natural language task description.

```bash
# Terminal A: start VLA inference node (loads model ~60 seconds from cache)
ros2 run arm_vla vla_inference_node

# Terminal B: send a task description
ros2 topic pub --once /vla/task_description std_msgs/msg/String \
  "data: 'pick up the red cube and place it in the yellow drop zone'"
```

The VLA model will run at ~3Hz, continuously publishing joint trajectories based on the camera feed and task description.

---

## VLA Model Setup (first time only)

The OpenVLA-7B model must be downloaded once (~15GB, takes 20-40 minutes):

```bash
python3 -c "
from transformers import AutoProcessor, AutoModelForVision2Seq
from transformers import BitsAndBytesConfig
import torch

processor = AutoProcessor.from_pretrained('openvla/openvla-7b', trust_remote_code=True)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForVision2Seq.from_pretrained(
    'openvla/openvla-7b',
    quantization_config=quant,
    device_map='auto',
    low_cpu_mem_usage=True,
    trust_remote_code=True
)
print('Model cached successfully')
"
```

After the first download, the model loads from local cache in ~60 seconds.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Package arm_gazebo not found` | Run `source /opt/ros/jazzy/setup.bash && source ~/robo_pro_ws/install/setup.bash` |
| Camera feed is grey in RViz2 | Kill and restart the image bridge (see Step 3 above) |
| Controllers fail to load | Wait 5 more seconds and retry — controller_manager needs time to initialise |
| `torch.cuda.is_available()` returns False | Install torch for your CUDA version: `pip3 install torch --index-url https://download.pytorch.org/whl/cu121` |
| VLA inference error: dtype mismatch | Ensure `transformers==4.44.0` and `accelerate==0.33.0` are installed |
| RViz2 Fixed Frame error | Set Fixed Frame to `base_link` in Global Options |

---

## Hardware Transition (real robot)

To deploy on a Raspberry Pi 5 with real servos:

1. Install ROS 2 Jazzy on the Pi
2. Set `ROS_DOMAIN_ID=42` on both machines
3. Run hardware nodes on the Pi:
```bash
ros2 run arm_hardware servo_controller_node
ros2 run arm_hardware camera_node --ros-args -p use_sim:=false
```
4. Run VLA node on the laptop (same commands as simulation)

The URDF hardware plugin switches from `mock_components/GenericSystem` to the PCA9685 I2C driver.

---

## Tech Stack

| Component | Technology |
|---|---|
| Robot OS | ROS 2 Jazzy Jalisco |
| Simulation | Gazebo Harmonic |
| Robot model | URDF + xacro |
| Motion control | ros2_control + JointTrajectoryController |
| Computer vision | OpenCV HSV colour filtering |
| Inverse kinematics | Analytical 4-DOF planar IK |
| VLA model | OpenVLA-7B (4-bit quantised) |
| GPU inference | PyTorch + CUDA 12.2 on RTX 4070 |
| Visualisation | RViz2 |

---

## License

Apache 2.0
