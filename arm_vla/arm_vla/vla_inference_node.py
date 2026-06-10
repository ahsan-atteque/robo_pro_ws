#!/usr/bin/env python3
# arm_vla/arm_vla/vla_inference_node.py
#
# VLA inference node.
# Loads OpenVLA-7B in 4-bit quantisation on the RTX 4070.
# Subscribes to:
#   /camera/image_raw          — current camera frame
#   /vla/task_description      — natural language task string
#   /joint_states              — current arm pose for context
#
# Publishes to:
#   /joint_trajectory          — trajectory commands for arm_controller
#   /gripper_controller/commands — gripper open/close commands
#   /joint_states              — direct joint state for RViz2 visualization
#
# Run with:
#   ros2 run arm_vla vla_inference_node

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String, Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from cv_bridge import CvBridge
import torch
import numpy as np
from PIL import Image as PILImage
import time
import threading


# ── Joint configuration ──────────────────────────────────────────────────────
ARM_JOINTS = ["joint_base", "joint_shoulder", "joint_elbow", "joint_wrist"]
ALL_JOINTS = ["joint_base", "joint_shoulder", "joint_elbow", "joint_wrist",
              "joint_gripper_left", "joint_gripper_right"]

# Scale factor: VLA action unit → degrees per inference step
# Tune this if arm moves too fast or too slow
ACTION_SCALE_DEG = 40.0

# How often to run inference (Hz) — limited by GPU speed
INFERENCE_HZ = 3


class VLAInferenceNode(Node):
    """
    Core VLA node. Loads OpenVLA-7B and runs inference at INFERENCE_HZ.

    The model receives:
      - A 224x224 RGB image from the overhead camera
      - A natural language task description prompt

    It outputs 7 action values representing joint deltas which are
    converted to joint trajectories and published to ros2_control.

    The node uses a background thread for model loading so ROS 2
    spinning starts immediately and the node appears in ros2 node list
    while the model is still loading.
    """

    def __init__(self):
        super().__init__("vla_inference_node")

        self.set_parameters([
            Parameter("use_sim_time", Parameter.Type.BOOL, True)
        ])

        # ── State ─────────────────────────────────────────────────────
        self.model         = None
        self.processor     = None
        self.model_ready   = False
        self.latest_frame  = None
        self.task_desc     = ""
        self.joint_pos     = {n: 0.0 for n in ALL_JOINTS}
        self.bridge        = CvBridge()
        self._inference_active = False

        # ── Publishers ────────────────────────────────────────────────
        self.traj_pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self.grip_pub = self.create_publisher(
            Float64MultiArray, "/gripper_controller/commands", 10)
        self.js_pub = self.create_publisher(
            JointState, "/joint_states", 10)

        # ── Subscribers ───────────────────────────────────────────────
        cam_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(
            Image, "/camera/image_raw",
            self._image_callback, cam_qos)
        self.create_subscription(
            String, "/vla/task_description",
            self._task_callback, 10)
        self.create_subscription(
            JointState, "/joint_states",
            self._joint_state_callback, 10)

        # ── Inference timer — fires at INFERENCE_HZ ───────────────────
        self.create_timer(1.0 / INFERENCE_HZ, self._inference_callback)

        # ── Load model in background thread ───────────────────────────
        self.get_logger().info("VLA node started — loading model in background...")
        threading.Thread(target=self._load_model, daemon=True).start()

    # ── Model loading ─────────────────────────────────────────────────

    def _load_model(self):
        """
        Loads OpenVLA-7B in 4-bit quantisation.
        Runs in a background thread so ROS 2 spinning is not blocked.
        Model loads from HuggingFace cache (~60 seconds).
        """
        try:
            from transformers import AutoProcessor, AutoModelForVision2Seq
            from transformers import BitsAndBytesConfig

            self.get_logger().info("Loading OpenVLA processor from cache...")
            self.processor = AutoProcessor.from_pretrained(
                "openvla/openvla-7b",
                trust_remote_code=True
            )

            self.get_logger().info("Loading OpenVLA model weights (4-bit)...")
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16
            )
            self.model = AutoModelForVision2Seq.from_pretrained(
                "openvla/openvla-7b",
                quantization_config=quant,
                device_map="auto",
                low_cpu_mem_usage=True,
                trust_remote_code=True
            )
            self.model.eval()

            vram_used = round(torch.cuda.memory_allocated() / 1e9, 2)
            vram_free = round(
                (torch.cuda.get_device_properties(0).total_memory
                 - torch.cuda.memory_allocated()) / 1e9, 2)

            self.model_ready = True
            self.get_logger().info(
                f"VLA model ready. "
                f"VRAM: {vram_used}GB used, {vram_free}GB free")
            self.get_logger().info(
                "Send a task on /vla/task_description to start inference")

        except Exception as e:
            self.get_logger().error(f"Model loading failed: {e}")

    # ── Callbacks ─────────────────────────────────────────────────────

    def _image_callback(self, msg: Image):
        """Store latest camera frame for inference."""
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, "rgb8")
        except Exception:
            pass

    def _task_callback(self, msg: String):
        """Update task description. Empty string pauses inference."""
        self.task_desc = msg.data
        if msg.data:
            self.get_logger().info(f'Task received: "{msg.data}"')
            self._inference_active = True
        else:
            self._inference_active = False
            self.get_logger().info("Task cleared — inference paused")

    def _joint_state_callback(self, msg: JointState):
        """Track current joint positions for context."""
        for i, name in enumerate(msg.name):
            if name in self.joint_pos and i < len(msg.position):
                self.joint_pos[name] = msg.position[i]

    # ── Inference ─────────────────────────────────────────────────────

    def _inference_callback(self):
        """
        Main inference loop. Runs at INFERENCE_HZ.

        Steps:
          1. Guard checks — model ready, frame available, task set
          2. Preprocess image to 224x224 PIL
          3. Build prompt string
          4. Run VLA forward pass → 7 action values
          5. Map action[0:4] → arm joint deltas
          6. Map action[6] → gripper open/close
          7. Publish trajectory + gripper commands
          8. Publish joint states for RViz2
        """
        if not self.model_ready:
            return
        if not self._inference_active:
            return
        if self.latest_frame is None:
            return
        if not self.task_desc:
            return

        try:
            # ── 1. Preprocess image ───────────────────────────────────
            pil_img = PILImage.fromarray(self.latest_frame).resize((224, 224))

            # ── 2. Build prompt ───────────────────────────────────────
            prompt = (
                f"In: What action should the robot take to "
                f"{self.task_desc}?\nOut:"
            )

            # ── 3. Tokenise inputs ────────────────────────────────────
            inputs = self.processor(prompt, pil_img, return_tensors="pt")
            inputs = {k: v.to("cuda").to(torch.float16) if v.dtype == torch.float32 else v.to("cuda") for k, v in inputs.items()}

            # ── 4. Forward pass ───────────────────────────────────────
            with torch.no_grad():
                action = self.model.predict_action(
                    **inputs,
                    unnorm_key="bridge_orig",
                    do_sample=False
                )
            # action shape: (7,) — joint deltas + gripper
            action_np = action.squeeze() if isinstance(action, np.ndarray) else action.squeeze().cpu().numpy()
            self.get_logger().info(f"Raw action: {[round(float(a), 4) for a in action_np]}")

            # ── 5. Arm joint trajectory ───────────────────────────────
            traj = JointTrajectory()
            traj.header.stamp = self.get_clock().now().to_msg()
            traj.joint_names  = ARM_JOINTS

            pt = JointTrajectoryPoint()
            new_positions = []
            for i, name in enumerate(ARM_JOINTS):
                delta_rad = np.radians(float(action_np[i]) * ACTION_SCALE_DEG)
                new_rad   = self.joint_pos[name] + delta_rad
                new_rad   = float(np.clip(new_rad, -np.pi, np.pi))
                self.joint_pos[name] = new_rad
                new_positions.append(new_rad)

            pt.positions       = new_positions
            pt.time_from_start = Duration(
                sec=0, nanosec=int(1e9 / INFERENCE_HZ))
            traj.points = [pt]
            self.traj_pub.publish(traj)

            # ── 6. Gripper command ────────────────────────────────────
            # action[6] > 0 = open, < 0 = close
            gripper_val = float(action_np[6]) if len(action_np) > 6 else 0.0
            # In bridge_orig: +1=open, -1=close, 0=maintain current
            if gripper_val > 0.1:
                grip_pos = 0.0   # open
            elif gripper_val < -0.1:
                grip_pos = 0.6   # close
            else:
                grip_pos = self.joint_pos["joint_gripper_left"]  # maintain current
            grip_msg = Float64MultiArray()
            grip_msg.data = [grip_pos, grip_pos]
            self.grip_pub.publish(grip_msg)
            self.joint_pos["joint_gripper_left"]  = grip_pos
            self.joint_pos["joint_gripper_right"] = grip_pos

            # Stop if arm reaches joint limits
            if abs(self.joint_pos["joint_base"]) > 3.0 or \
               abs(self.joint_pos["joint_shoulder"]) > 1.5:
                self.get_logger().warn("Joint limit reached — pausing inference")
                self._inference_active = False
                return

            # ── 7. Publish joint states for RViz2 ─────────────────────
            js = JointState()
            js.header.stamp    = self.get_clock().now().to_msg()
            js.header.frame_id = "base_link"
            js.name     = ALL_JOINTS
            js.position = [self.joint_pos[n] for n in ALL_JOINTS]
            js.velocity = [0.0] * 6
            js.effort   = [float("nan")] * 6
            self.js_pub.publish(js)

            self.get_logger().info(
                f"Action: {[round(float(a), 3) for a in action_np[:4]]} "
                f"gripper={'open' if gripper_val > 0 else 'close'}")

        except Exception as e:
            self.get_logger().error(f"Inference error: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = VLAInferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
