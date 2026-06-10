#!/usr/bin/env python3
# arm_hardware/arm_hardware/camera_node.py
#
# Simulation-aware camera node.
# use_sim:=true  → subscribes to Gazebo-bridged /camera/image_raw
#                  and republishes on /camera/image_processed
# use_sim:=false → opens the physical V4L2 USB camera on the Pi

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class CameraNode(Node):

    def __init__(self):
        super().__init__('camera_node')

        # ── Parameters ────────────────────────────────────────────────
        self.declare_parameter('use_sim',   True)
        self.declare_parameter('device_id', 0)       # /dev/video0 on Pi
        self.declare_parameter('width',     640)
        self.declare_parameter('height',    480)
        self.declare_parameter('fps',       30)

        use_sim = self.get_parameter('use_sim').value
        self.bridge = CvBridge()

        if use_sim:
            # Simulation mode — the Gazebo image bridge already publishes
            # /camera/image_raw so we subscribe to it and re-publish with
            # an optional preprocessing step (resize for VLA input etc.)
            self.get_logger().info('Camera node: SIMULATION mode')
            self.sub = self.create_subscription(
                Image,
                '/camera/image_raw',
                self._sim_callback,
                10
            )
            self.pub = self.create_publisher(
                Image, '/camera/image_processed', 10)

        else:
            # Real hardware mode — opens /dev/video0 (or device_id param)
            dev = self.get_parameter('device_id').value
            w   = self.get_parameter('width').value
            h   = self.get_parameter('height').value
            fps = self.get_parameter('fps').value

            self.get_logger().info(f'Camera node: REAL mode — /dev/video{dev}')
            self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self.cap.set(cv2.CAP_PROP_FPS,          fps)

            if not self.cap.isOpened():
                self.get_logger().fatal(f'Cannot open camera device {dev}')
                raise RuntimeError('Camera open failed')

            self.pub   = self.create_publisher(Image, '/camera/image_raw', 10)
            self.timer = self.create_timer(1.0 / fps, self._real_callback)

    def _sim_callback(self, msg: Image):
        # Receive Gazebo frame, optionally preprocess, republish
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        # Uncomment to resize for VLA input:
        # frame = cv2.resize(frame, (224, 224))
        out = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        out.header = msg.header   # preserve sim timestamp
        self.pub.publish(out)

    def _real_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn('Frame capture failed — skipping')
            return
        msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_link'
        self.pub.publish(msg)

    def destroy_node(self):
        # Always release the hardware capture device cleanly
        if hasattr(self, 'cap'):
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()