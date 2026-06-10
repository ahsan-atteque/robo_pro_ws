#!/usr/bin/env python3
# arm_hardware/arm_hardware/gripper_action_server.py
#
# Implements a ROS 2 action server for the gripper.
# Accepts control_msgs/action/GripperCommand goals (position + max_effort).
# In sim: publishes to the ros2_controller gripper topic.
# On real hardware: drives the SG90 servo directly via PCA9685.

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from control_msgs.action import GripperCommand
import numpy as np
import time
import importlib

try:
    board = importlib.import_module('board')
    busio = importlib.import_module('busio')
    pca_module = importlib.import_module('adafruit_pca9685')
    PCA9685 = pca_module.PCA9685
    servo_module = importlib.import_module('adafruit_motor.servo')
    adafruit_servo = servo_module
    HAS_HARDWARE = True
except ImportError:
    HAS_HARDWARE = False

# Gripper servo config
GRIPPER_CHANNEL = 4
GRIPPER_OPEN_DEG   = 10.0   # degrees when fully open
GRIPPER_CLOSED_DEG = 90.0   # degrees when fully closed
GRIPPER_STEP_DELAY = 0.02   # seconds between interpolation steps


class GripperActionServer(Node):

    def __init__(self):
        super().__init__('gripper_action_server')

        # Hardware init
        self.current_pos = 0.0   # radians, 0 = open
        self.gripper_servo = None

        if HAS_HARDWARE:
            i2c = busio.I2C(board.SCL, board.SDA)
            pca = PCA9685(i2c)
            pca.frequency = 50
            self.gripper_servo = adafruit_servo.Servo(
                pca.channels[GRIPPER_CHANNEL],
                min_pulse=500, max_pulse=2500)
            self.gripper_servo.angle = GRIPPER_OPEN_DEG

        # Action server — uses ReentrantCallbackGroup so it can handle
        # cancel requests while a goal is executing
        cb_group = ReentrantCallbackGroup()
        self._action_server = ActionServer(
            self,
            GripperCommand,
            '/gripper_controller/gripper_cmd',
            execute_callback=self._execute_callback,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=cb_group
        )
        self.get_logger().info('Gripper action server ready')

    def _goal_callback(self, goal_request):
        # Accept all goals — could add validation here
        self.get_logger().info(
            f'Gripper goal received: position={goal_request.command.position:.3f}')
        return GoalResponse.ACCEPT

    def _cancel_callback(self, goal_handle):
        self.get_logger().info('Gripper cancel requested')
        return CancelResponse.ACCEPT

    async def _execute_callback(self, goal_handle):
        """
        Executes a gripper command by interpolating from the current
        position to the goal position. Publishes feedback at each step.
        Goal position is in radians: 0.0 = open, 0.6 = closed.
        """
        target_rad = goal_handle.request.command.position
        target_deg = float(np.clip(
            np.degrees(target_rad),
            GRIPPER_OPEN_DEG,
            GRIPPER_CLOSED_DEG
        ))
        start_deg  = np.degrees(self.current_pos)
        steps = 30

        feedback_msg = GripperCommand.Feedback()

        for step in range(1, steps + 1):
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                return GripperCommand.Result()

            t = step / steps
            interp_deg = start_deg + t * (target_deg - start_deg)
            interp_rad = np.radians(interp_deg)

            if HAS_HARDWARE and self.gripper_servo:
                self.gripper_servo.angle = interp_deg

            self.current_pos = interp_rad

            # Publish feedback so clients can monitor progress
            feedback_msg.position  = interp_rad
            feedback_msg.reached_goal = False
            goal_handle.publish_feedback(feedback_msg)
            time.sleep(GRIPPER_STEP_DELAY)

        goal_handle.succeed()
        result = GripperCommand.Result()
        result.position      = self.current_pos
        result.reached_goal  = True
        result.stalled       = False
        return result


def main(args=None):
    rclpy.init(args=args)
    node = GripperActionServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()