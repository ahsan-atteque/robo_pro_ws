#!/usr/bin/env python3
# arm_vla/arm_vla/task_manager_node.py
#
# Orchestrates task execution. Accepts task strings from the operator
# and broadcasts them to the VLA inference node. Tracks state machine.

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from enum import Enum, auto


class TaskState(Enum):
    IDLE         = auto()
    DETECTING    = auto()
    REACHING     = auto()
    GRASPING     = auto()
    TRANSPORTING = auto()
    RELEASING    = auto()
    HOMING       = auto()
    FAULT        = auto()


# These are example tasks — the VLA can handle any natural language
# description of a manipulation task in this workspace
TASK_LIBRARY = [
    "pick up the red cube and place it in the yellow drop zone",
    "push the red cube to the left side of the table",
    "pick up the red cube and move it closer to the arm base",
    "sort the objects by colour into separate zones",
    "stack the cubes from largest to smallest",
    "grasp the nearest object and place it in the container",
]


class TaskManagerNode(Node):

    def __init__(self):
        super().__init__('task_manager_node')

        self.state        = TaskState.IDLE
        self.current_task = ''

        # ── Publishers ────────────────────────────────────────────────
        # VLA node subscribes to this to know what to do
        self.task_pub = self.create_publisher(
            String, '/vla/task_description', 10)
        # Status topic — useful for monitoring in RViz2 or a dashboard
        self.status_pub = self.create_publisher(
            String, '/task/status', 10)

        # ── Services ──────────────────────────────────────────────────
        # Call /task/start to begin the default task
        self.create_service(Trigger, '/task/start',  self._start_callback)
        # Call /task/reset to stop whatever is happening
        self.create_service(Trigger, '/task/reset',  self._reset_callback)
        # Call /task/next to cycle through TASK_LIBRARY
        self.create_service(Trigger, '/task/next',   self._next_callback)

        # Subscriber — operator can also publish a task string directly
        self.create_subscription(
            String, '/task/set_description',
            self._set_description_callback, 10)

        # Publish status every 500ms
        self.create_timer(0.5, self._publish_status)

        self._task_index = 0
        self.get_logger().info('Task manager ready')
        self.get_logger().info(f'Available tasks: {len(TASK_LIBRARY)}')
        for i, t in enumerate(TASK_LIBRARY):
            self.get_logger().info(f'  [{i}] {t}')

    # ── Internal helpers ──────────────────────────────────────────────

    def _set_task(self, description: str):
        self.current_task = description
        msg = String()
        msg.data = description
        self.task_pub.publish(msg)
        self._transition(TaskState.DETECTING)
        self.get_logger().info(f'Task set: "{description}"')

    def _transition(self, new_state: TaskState):
        self.get_logger().info(
            f'State: {self.state.name} → {new_state.name}')
        self.state = new_state

    # ── Service callbacks ─────────────────────────────────────────────

    def _start_callback(self, request, response):
        if self.state != TaskState.IDLE:
            response.success = False
            response.message = f'Busy: {self.state.name}'
            return response
        self._set_task(TASK_LIBRARY[self._task_index])
        response.success = True
        response.message = f'Started: {self.current_task}'
        return response

    def _reset_callback(self, request, response):
        # Publish empty string to stop the VLA inference loop
        self.current_task = ''
        msg = String()
        msg.data = ''
        self.task_pub.publish(msg)
        self._transition(TaskState.IDLE)
        response.success = True
        response.message = 'Reset to IDLE'
        return response

    def _next_callback(self, request, response):
        # Cycle to the next task in the library
        self._task_index = (self._task_index + 1) % len(TASK_LIBRARY)
        self._set_task(TASK_LIBRARY[self._task_index])
        response.success = True
        response.message = f'Task [{self._task_index}]: {self.current_task}'
        return response

    def _set_description_callback(self, msg: String):
        # Direct string input from operator — bypasses the task library
        self._set_task(msg.data)

    def _publish_status(self):
        msg = String()
        msg.data = f'state={self.state.name} | task="{self.current_task}"'
        self.status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TaskManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()