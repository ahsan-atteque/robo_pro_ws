#!/usr/bin/env python3
# arm_hardware/arm_hardware/closed_loop_pick_place.py
#
# Closed-loop pick and place node.
#
# Pipeline:
#   1. Subscribe to /detection/red_cube and /detection/drop_zone
#   2. Transform detected positions from camera_link → base_link using TF2
#   3. Compute joint angles using analytical inverse kinematics
#   4. Execute pick and place sequence using computed angles
#
# Run with:
#   ros2 run arm_hardware closed_loop_pick_place

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import PointStamped
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from builtin_interfaces.msg import Duration
import tf2_ros
import tf2_geometry_msgs
import numpy as np
import time
import math


# ── Arm geometry (metres) — must match arm.urdf.xacro ───────────────────────
L1 = 0.10   # base link height
L2 = 0.15   # link1 → link2
L3 = 0.13   # link2 → link3
L4 = 0.08   # link3 → end effector

# Joint limits (radians)
BASE_MIN,     BASE_MAX     = -math.pi,    math.pi
SHOULDER_MIN, SHOULDER_MAX = -math.pi/2, math.pi/2
ELBOW_MIN,    ELBOW_MAX    = -math.pi/2, math.pi/2
WRIST_MIN,    WRIST_MAX    = -math.pi/2, math.pi/2

ARM_JOINTS = ["joint_base", "joint_shoulder", "joint_elbow", "joint_wrist"]
ALL_JOINTS = ["joint_base", "joint_shoulder", "joint_elbow", "joint_wrist",
              "joint_gripper_left", "joint_gripper_right"]

GRIPPER_OPEN   = [0.0, 0.0]
GRIPPER_CLOSED = [0.6, 0.6]

INTERPOLATION_STEPS = 60
HOVER_HEIGHT = 0.08   # metres above target before descending
GRASP_HEIGHT = 0.01   # metres above table surface for grasping


class ClosedLoopPickPlace(Node):
    """
    Closed-loop pick and place using vision detections and analytical IK.

    The node waits for stable detections of both the red cube and drop zone,
    then executes the full pick and place sequence using computed joint angles.
    """

    def __init__(self):
        super().__init__("closed_loop_pick_place")

        self.set_parameters([
            Parameter("use_sim_time", Parameter.Type.BOOL, True)
        ])

        # ── TF2 buffer for coordinate transforms ──────────────────────
        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── Publishers ────────────────────────────────────────────────
        self.arm_pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self.gripper_pub = self.create_publisher(
            Float64MultiArray, "/gripper_controller/commands", 10)
        self.js_pub = self.create_publisher(
            JointState, "/joint_states", 10)

        # ── Detection subscribers ─────────────────────────────────────
        self.cube_pos = None
        self.zone_pos = None

        self.create_subscription(
            PointStamped, "/detection/red_cube",
            self._cube_callback, 10)
        self.create_subscription(
            PointStamped, "/detection/drop_zone",
            self._zone_callback, 10)

        # ── State tracking ────────────────────────────────────────────
        self.current_arm  = [0.0, 0.0, 0.0, 0.0]
        self.current_grip = [0.0, 0.0]

        self.get_logger().info("Closed loop pick and place ready")
        self.get_logger().info("Waiting for detections...")

        # Wait for detections then execute
        self.create_timer(0.5, self._check_and_run)
        self._ran = False

    def _cube_callback(self, msg: PointStamped):
        self.cube_pos = msg

    def _zone_callback(self, msg: PointStamped):
        self.zone_pos = msg

    def _check_and_run(self):
        """Wait until both detections are stable, then run once."""
        if self._ran:
            return
        if self.cube_pos is None or self.zone_pos is None:
            self.get_logger().info(
                "Waiting... cube=%s zone=%s" % (
                    self.cube_pos is not None,
                    self.zone_pos is not None))
            return

        self._ran = True
        self.get_logger().info("Both detections received — starting sequence")
        time.sleep(1.0)
        self._run_sequence()

    # ── Coordinate transform ──────────────────────────────────────────

    def _transform_to_base(self, point_stamped: PointStamped):
        """
        Transform a PointStamped from camera_link frame to base_link frame.
        Returns (x, y, z) in base_link coordinates, or None if transform fails.
        """
        try:
            transformed = self.tf_buffer.transform(
                point_stamped,
                "base_link",
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
            return (
                transformed.point.x,
                transformed.point.y,
                transformed.point.z
            )
        except Exception as e:
            self.get_logger().error(f"TF transform failed: {e}")
            return None

    # ── Analytical Inverse Kinematics ─────────────────────────────────

    def _solve_ik(self, target_x: float, target_y: float, target_z: float):
        """
        Analytical IK for a 4-DOF planar arm with base rotation.

        The arm has:
          - joint_base:     rotates in XY plane (yaw)
          - joint_shoulder: pitch in the vertical plane
          - joint_elbow:    pitch in the vertical plane
          - joint_wrist:    fine pitch adjustment

        Steps:
          1. Compute base angle from XY target position
          2. Compute radial distance from base to target
          3. Solve 2-link planar IK for shoulder + elbow
          4. Set wrist to keep end effector level

        Returns [base, shoulder, elbow, wrist] in radians, or None if unreachable.
        """
        # Step 1: Base rotation — angle in XY plane
        base_angle = math.atan2(target_y, target_x)
        base_angle = float(np.clip(base_angle, BASE_MIN, BASE_MAX))

        # Step 2: Radial distance from base axis to target in XY
        r = math.sqrt(target_x**2 + target_y**2)

        # Step 3: Vertical offset from shoulder joint
        # Shoulder joint is at height L1 from base_link
        dz = target_z - L1

        # Step 4: 2-link IK for shoulder + elbow
        # Available reach: L2 (shoulder→elbow) + L3 (elbow→wrist)
        # We reserve L4 for the wrist link
        reach = math.sqrt(r**2 + dz**2)
        max_reach = L2 + L3
        min_reach = abs(L2 - L3)

        if reach > max_reach:
            self.get_logger().warn(
                f"Target ({target_x:.3f}, {target_y:.3f}, {target_z:.3f}) "
                f"is out of reach (distance={reach:.3f}m, max={max_reach:.3f}m). "
                f"Clamping to max reach.")
            reach = max_reach * 0.95

        if reach < min_reach:
            self.get_logger().warn(f"Target too close (distance={reach:.3f}m)")
            reach = min_reach * 1.05

        # Cosine rule for elbow angle
        cos_elbow = (L2**2 + L3**2 - reach**2) / (2 * L2 * L3)
        cos_elbow = float(np.clip(cos_elbow, -1.0, 1.0))
        elbow_angle = math.acos(cos_elbow) - math.pi  # negative = bent forward

        # Shoulder angle
        alpha = math.atan2(dz, r)
        cos_alpha2 = (L2**2 + reach**2 - L3**2) / (2 * L2 * reach)
        cos_alpha2 = float(np.clip(cos_alpha2, -1.0, 1.0))
        alpha2 = math.acos(cos_alpha2)
        shoulder_angle = -(alpha + alpha2)  # negative = lean forward

        # Wrist angle — keep end effector roughly level
        wrist_angle = -(shoulder_angle + elbow_angle)
        wrist_angle = float(np.clip(wrist_angle, WRIST_MIN, WRIST_MAX))

        # Clamp all angles to joint limits
        shoulder_angle = float(np.clip(shoulder_angle, SHOULDER_MIN, SHOULDER_MAX))
        elbow_angle    = float(np.clip(elbow_angle,    ELBOW_MIN,    ELBOW_MAX))

        return [base_angle, shoulder_angle, elbow_angle, wrist_angle]

    # ── Motion primitives ─────────────────────────────────────────────

    def _publish_js(self, arm: list, grip: list):
        msg = JointState()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.name     = ALL_JOINTS
        msg.position = list(arm) + list(grip)
        msg.velocity = [0.0] * 6
        msg.effort   = [float("nan")] * 6
        self.js_pub.publish(msg)

    def _move_arm(self, target_angles: list, label: str, duration_sec: float = 2.0):
        """Move arm to target joint angles with smooth RViz2 interpolation."""
        self.get_logger().info(
            f"Moving to {label}: "
            f"{[round(a,2) for a in target_angles]} over {duration_sec}s")

        traj = JointTrajectory()
        traj.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint()
        pt.positions       = target_angles
        pt.time_from_start = Duration(sec=int(duration_sec), nanosec=0)
        traj.points = [pt]
        self.arm_pub.publish(traj)

        start = list(self.current_arm)
        step_delay = duration_sec / INTERPOLATION_STEPS
        for i in range(1, INTERPOLATION_STEPS + 1):
            t = i / INTERPOLATION_STEPS
            interp = [start[j] + t * (target_angles[j] - start[j])
                      for j in range(4)]
            self._publish_js(interp, self.current_grip)
            time.sleep(step_delay)

        self.current_arm = list(target_angles)
        time.sleep(0.3)

    def _move_gripper(self, position: list, label: str):
        self.get_logger().info(f"Gripper: {label}")
        msg = Float64MultiArray()
        msg.data = position
        self.gripper_pub.publish(msg)

        start = list(self.current_grip)
        for i in range(1, 25):
            t = i / 24
            interp = [start[j] + t * (position[j] - start[j]) for j in range(2)]
            self._publish_js(self.current_arm, interp)
            time.sleep(0.04)

        self.current_grip = list(position)
        time.sleep(0.3)

    # ── Main sequence ─────────────────────────────────────────────────

    def _run_sequence(self):
        """
        Full closed-loop pick and place sequence.
        Uses live camera detections transformed to base_link via TF.
        """

        # ── Transform detected positions to base_link ──────────────
        self.get_logger().info("Transforming cube position to base_link...")
        cube_base = self._transform_to_base(self.cube_pos)
        zone_base = self._transform_to_base(self.zone_pos)

        if cube_base is None or zone_base is None:
            self.get_logger().error(
                "TF transform failed — falling back to hardcoded positions")
            # Fallback positions from SDF world file
            cube_base = (0.25, 0.0,  0.005)   # relative to base_link
            zone_base = (-0.20, 0.15, -0.008)

        cx, cy, cz = cube_base
        zx, zy, zz = zone_base

        self.get_logger().info(f"Cube in base_link: ({cx:.3f}, {cy:.3f}, {cz:.3f})")
        self.get_logger().info(f"Zone in base_link: ({zx:.3f}, {zy:.3f}, {zz:.3f})")

        # ── Compute IK for each pose ───────────────────────────────
        home_angles        = [0.0, 0.0, 0.0, 0.0]
        above_cube_angles  = self._solve_ik(cx, cy, cz + HOVER_HEIGHT)
        grasp_cube_angles  = self._solve_ik(cx, cy, cz + GRASP_HEIGHT)
        above_zone_angles  = self._solve_ik(zx, zy, zz + HOVER_HEIGHT)
        release_zone_angles = self._solve_ik(zx, zy, zz + GRASP_HEIGHT)

        if None in [above_cube_angles, grasp_cube_angles,
                    above_zone_angles, release_zone_angles]:
            self.get_logger().error("IK solver failed — aborting sequence")
            return

        self.get_logger().info("IK solutions computed — executing sequence")

        # ── Execute sequence ───────────────────────────────────────
        self.get_logger().info("=== STEP 1: Home ===")
        self._move_arm(home_angles, "home", 2.0)

        self.get_logger().info("=== STEP 2: Open gripper ===")
        self._move_gripper(GRIPPER_OPEN, "open")

        self.get_logger().info("=== STEP 3: Above red cube ===")
        self._move_arm(above_cube_angles, "above_cube", 2.5)

        self.get_logger().info("=== STEP 4: Lower onto cube ===")
        self._move_arm(grasp_cube_angles, "grasp_cube", 1.5)

        self.get_logger().info("=== STEP 5: Close gripper ===")
        self._move_gripper(GRIPPER_CLOSED, "closed")

        self.get_logger().info("=== STEP 6: Lift cube ===")
        self._move_arm(above_cube_angles, "lift", 1.5)

        self.get_logger().info("=== STEP 7: Above drop zone ===")
        self._move_arm(above_zone_angles, "above_zone", 2.5)

        self.get_logger().info("=== STEP 8: Lower into zone ===")
        self._move_arm(release_zone_angles, "release", 1.5)

        self.get_logger().info("=== STEP 9: Open gripper ===")
        self._move_gripper(GRIPPER_OPEN, "open")

        self.get_logger().info("=== STEP 10: Lift after release ===")
        self._move_arm(above_zone_angles, "lift_after", 1.5)

        self.get_logger().info("=== STEP 11: Return home ===")
        self._move_arm(home_angles, "home", 2.5)

        self.get_logger().info("=== SEQUENCE COMPLETE ===")


def main(args=None):
    rclpy.init(args=args)
    node = ClosedLoopPickPlace()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
