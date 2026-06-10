#!/usr/bin/env python3
# arm_hardware/arm_hardware/pick_and_place_node.py
#
# Pick and place sequence node with tuned joint angles.
# Based on TF measurements:
#   - Red cube is at (0.25, 0.0, 0.425) in world frame
#   - Arm base_link is at z=0.42 on the table
#   - So cube is at approx (0.25, 0.0, 0.005) relative to base_link
#   - Drop zone is at (-0.20, 0.15, 0.412) in world frame
#
# Joint angle conventions:
#   joint_base:     rotates around Z axis (yaw) — positive = counterclockwise
#   joint_shoulder: rotates around Y axis — negative = lean forward
#   joint_elbow:    rotates around Y axis — positive = bend up
#   joint_wrist:    rotates around Y axis — fine positioning

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from builtin_interfaces.msg import Duration
import time


# ── Tuned poses based on TF measurements ────────────────────────────────────
# Order: [joint_base, joint_shoulder, joint_elbow, joint_wrist]
#
# The arm links are:
#   base → link1 (l1=0.10m vertical)
#   link1 → link2 (l2=0.13m)
#   link2 → link3 (l3=0.10m)
#   link3 → link4 (l4=0.06m)
# Total reach: 0.10 + 0.13 + 0.10 + 0.06 = 0.39m
#
# Red cube at (0.25, 0.0) from base — needs base rotation ~0.0 (straight forward)
# Drop zone at (-0.20, 0.15) — needs base rotation ~2.5 rad (left and back)

POSES = {
    # Straight up safe position
    "home":         [0.0,   0.0,   0.0,   0.0],

    # Reach forward toward red cube — base points forward (0.0 rad)
    # shoulder leans forward, elbow bends to position EE over cube
    "above_cube":   [0.0,  -0.8,   1.2,  -0.2],

    # Lower onto cube — increase shoulder lean
    "grasp_cube":   [0.0,  -1.1,   1.4,   0.0],

    # Lift straight back up
    "lift_cube":    [0.0,  -0.8,   1.2,  -0.2],

    # Rotate to drop zone — base rotates ~2.5 rad (left-back direction)
    "above_drop":   [2.5,  -0.8,   1.2,  -0.2],

    # Lower into drop zone
    "release_drop": [2.5,  -1.1,   1.4,   0.0],

    # Lift back up
    "lift_after":   [2.5,  -0.8,   1.2,  -0.2],
}

GRIPPER_OPEN   = [0.0, 0.0]
GRIPPER_CLOSED = [0.6, 0.6]

ARM_JOINTS   = ["joint_base", "joint_shoulder", "joint_elbow", "joint_wrist"]
ALL_JOINTS   = ["joint_base", "joint_shoulder", "joint_elbow", "joint_wrist",
                "joint_gripper_left", "joint_gripper_right"]

INTERPOLATION_STEPS = 60


class PickAndPlaceNode(Node):

    def __init__(self):
        super().__init__("pick_and_place_node")

        self.set_parameters([
            Parameter("use_sim_time", Parameter.Type.BOOL, True)
        ])

        self.arm_pub = self.create_publisher(
            JointTrajectory,
            "/arm_controller/joint_trajectory",
            10
        )

        self.gripper_pub = self.create_publisher(
            Float64MultiArray,
            "/gripper_controller/commands",
            10
        )

        self.js_pub = self.create_publisher(
            JointState,
            "/joint_states",
            10
        )

        self.current_arm  = [0.0, 0.0, 0.0, 0.0]
        self.current_grip = [0.0, 0.0]

        time.sleep(2.0)

        self.get_logger().info("Pick and place sequence starting")
        self._run_sequence()

    def _publish_joint_state(self, arm: list, grip: list):
        msg = JointState()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.name     = ALL_JOINTS
        msg.position = list(arm) + list(grip)
        msg.velocity = [0.0] * 6
        msg.effort   = [float("nan")] * 6
        self.js_pub.publish(msg)

    def _move_arm(self, pose_name: str, duration_sec: float = 2.0):
        target = POSES[pose_name]
        start  = list(self.current_arm)

        self.get_logger().info(f"→ {pose_name}: {[round(v,2) for v in target]}")

        # Send to arm_controller
        traj = JointTrajectory()
        traj.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint()
        pt.positions       = target
        pt.time_from_start = Duration(sec=int(duration_sec), nanosec=0)
        traj.points = [pt]
        self.arm_pub.publish(traj)

        # Smooth interpolation for RViz2
        step_delay = duration_sec / INTERPOLATION_STEPS
        for i in range(1, INTERPOLATION_STEPS + 1):
            t = i / INTERPOLATION_STEPS
            interp = [start[j] + t * (target[j] - start[j]) for j in range(4)]
            self._publish_joint_state(interp, self.current_grip)
            time.sleep(step_delay)

        self.current_arm = list(target)
        time.sleep(0.3)

    def _move_gripper(self, position: list, label: str):
        self.get_logger().info(f"→ gripper {label}")

        msg = Float64MultiArray()
        msg.data = position
        self.gripper_pub.publish(msg)

        start = list(self.current_grip)
        for i in range(1, 25):
            t = i / 24
            interp = [start[j] + t * (position[j] - start[j]) for j in range(2)]
            self._publish_joint_state(self.current_arm, interp)
            time.sleep(0.04)

        self.current_grip = list(position)
        time.sleep(0.2)

    def _run_sequence(self):
        self.get_logger().info("=== STEP 1: Home ===")
        self._move_arm("home", 2.0)

        self.get_logger().info("=== STEP 2: Open gripper ===")
        self._move_gripper(GRIPPER_OPEN, "open")

        self.get_logger().info("=== STEP 3: Above red cube ===")
        self._move_arm("above_cube", 2.5)

        self.get_logger().info("=== STEP 4: Lower onto cube ===")
        self._move_arm("grasp_cube", 2.0)

        self.get_logger().info("=== STEP 5: Close gripper ===")
        self._move_gripper(GRIPPER_CLOSED, "closed")

        self.get_logger().info("=== STEP 6: Lift cube ===")
        self._move_arm("lift_cube", 2.0)

        self.get_logger().info("=== STEP 7: Above drop zone ===")
        self._move_arm("above_drop", 2.5)

        self.get_logger().info("=== STEP 8: Lower into drop zone ===")
        self._move_arm("release_drop", 2.0)

        self.get_logger().info("=== STEP 9: Open gripper ===")
        self._move_gripper(GRIPPER_OPEN, "open")

        self.get_logger().info("=== STEP 10: Lift after release ===")
        self._move_arm("lift_after", 2.0)

        self.get_logger().info("=== STEP 11: Return home ===")
        self._move_arm("home", 2.5)

        self.get_logger().info("=== SEQUENCE COMPLETE ===")


def main(args=None):
    rclpy.init(args=args)
    node = PickAndPlaceNode()
    node.destroy_node()
    rclpy.shutdown()
