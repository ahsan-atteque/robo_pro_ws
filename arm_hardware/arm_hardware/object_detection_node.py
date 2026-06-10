#!/usr/bin/env python3
# arm_hardware/arm_hardware/object_detection_node.py
#
# Detects the red cube and yellow drop zone from the camera feed.
# Uses HSV colour filtering — much faster and more reliable than
# a neural detector for objects with known, controlled colours.
#
# Publishes:
#   /detection/red_cube    geometry_msgs/PointStamped — pixel + estimated depth
#   /detection/drop_zone   geometry_msgs/PointStamped — pixel + estimated depth
#   /detection/image       sensor_msgs/Image          — annotated debug image
#
# Run with:
#   ros2 run arm_hardware object_detection_node

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge
import cv2
import numpy as np


# ── HSV colour ranges ────────────────────────────────────────────────────────
# HSV: Hue 0-179, Saturation 0-255, Value 0-255 in OpenCV
#
# Red wraps around 0/180 in HSV so we need two ranges
RED_LOWER_1  = np.array([0,   120, 70])
RED_UPPER_1  = np.array([10,  255, 255])
RED_LOWER_2  = np.array([170, 120, 70])
RED_UPPER_2  = np.array([180, 255, 255])

# Yellow drop zone
YELLOW_LOWER = np.array([20,  100, 100])
YELLOW_UPPER = np.array([35,  255, 255])

# Minimum contour area in pixels — filters out noise
MIN_AREA_RED    = 100
MIN_AREA_YELLOW = 200

# Camera intrinsics — approximate for the simulated 640x480 camera
# These values come from the URDF: horizontal_fov = 1.047 rad (60 degrees)
# fx = fy = (width/2) / tan(fov/2) = 320 / tan(0.5235) = 320 / 0.5773 = 554
CAMERA_FX = 554.0
CAMERA_FY = 554.0
CAMERA_CX = 320.0   # principal point x (image width / 2)
CAMERA_CY = 240.0   # principal point y (image height / 2)

# Estimated real-world object sizes in metres (used for depth estimation)
CUBE_SIZE_M      = 0.04   # red cube is 4cm
DROP_ZONE_SIZE_M = 0.12   # yellow drop zone is 12cm


class ObjectDetectionNode(Node):
    """
    Detects the red cube and yellow drop zone from the camera feed.

    Detection pipeline for each object:
      1. Convert BGR frame to HSV colour space
      2. Apply colour range mask to isolate pixels of interest
      3. Apply morphological operations to clean up noise
      4. Find contours and select the largest one
      5. Compute centroid and bounding box
      6. Estimate depth from apparent size vs known real size
      7. Back-project pixel coordinates to 3D camera coordinates
      8. Publish as PointStamped message
    """

    def __init__(self):
        super().__init__("object_detection_node")

        self.set_parameters([
            Parameter("use_sim_time", Parameter.Type.BOOL, True)
        ])

        self.bridge = CvBridge()

        # ── Subscribers ───────────────────────────────────────────────
        self.create_subscription(
            Image,
            "/camera/image_raw",
            self._image_callback,
            10
        )

        # ── Publishers ────────────────────────────────────────────────
        self.cube_pub = self.create_publisher(
            PointStamped,
            "/detection/red_cube",
            10
        )
        self.zone_pub = self.create_publisher(
            PointStamped,
            "/detection/drop_zone",
            10
        )
        self.debug_pub = self.create_publisher(
            Image,
            "/detection/image",
            10
        )

        self.get_logger().info("Object detection node ready")
        self.get_logger().info("Subscribing to /camera/image_raw")
        self.get_logger().info("Publishing detections on /detection/red_cube and /detection/drop_zone")

    def _image_callback(self, msg: Image):
        """
        Main detection callback. Runs on every camera frame.
        Detects red cube and yellow drop zone, publishes results.
        """
        # Convert ROS Image to OpenCV BGR
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        # Convert to HSV for colour filtering

        # Draw header on debug image
        debug = frame.copy()

        # ── Detect red cube ───────────────────────────────────────────
        cube_point = self._detect_object(
            hsv=hsv,
            debug=debug,
            lower1=RED_LOWER_1,
            upper1=RED_UPPER_1,
            lower2=RED_LOWER_2,
            upper2=RED_UPPER_2,
            min_area=MIN_AREA_RED,
            real_size=CUBE_SIZE_M,
            label="RED CUBE",
            colour=(0, 0, 255),   # BGR red for annotation
            stamp=msg.header.stamp
        )

        if cube_point is not None:
            self.cube_pub.publish(cube_point)

        # ── Detect yellow drop zone ───────────────────────────────────
        zone_point = self._detect_object(
            hsv=hsv,
            debug=debug,
            lower1=YELLOW_LOWER,
            upper1=YELLOW_UPPER,
            lower2=None,
            upper2=None,
            min_area=MIN_AREA_YELLOW,
            real_size=DROP_ZONE_SIZE_M,
            label="DROP ZONE",
            colour=(0, 255, 255),   # BGR yellow for annotation
            stamp=msg.header.stamp
        )

        if zone_point is not None:
            self.zone_pub.publish(zone_point)

        # ── Publish annotated debug image ─────────────────────────────
        # View this in RViz2 by adding an Image display on /detection/image
        debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding="rgb8")
        debug_msg.header = msg.header
        self.debug_pub.publish(debug_msg)

    def _detect_object(self, hsv, debug, lower1, upper1,
                       lower2, upper2, min_area, real_size,
                       label, colour, stamp):
        """
        Detects a single coloured object in the HSV image.

        Args:
            hsv:       HSV image (numpy array)
            debug:     BGR image to draw annotations on (modified in place)
            lower1/upper1: primary HSV range
            lower2/upper2: secondary HSV range (for red which wraps around)
                           pass None if not needed
            min_area:  minimum contour area to count as a detection
            real_size: known real-world size of object in metres
            label:     text label for debug annotation
            colour:    BGR colour tuple for annotation
            stamp:     timestamp from original image message

        Returns:
            PointStamped with 3D position in camera frame, or None
        """
        # Build mask from colour range(s)
        mask = cv2.inRange(hsv, lower1, upper1)
        if lower2 is not None:
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask  = cv2.bitwise_or(mask, mask2)

        # Morphological operations:
        # Erode removes small noise pixels
        # Dilate fills gaps in the object mask
        kernel = np.ones((5, 5), np.uint8)
        mask   = cv2.erode(mask,   kernel, iterations=1)
        mask   = cv2.dilate(mask,  kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Select largest contour by area
        largest = max(contours, key=cv2.contourArea)
        area    = cv2.contourArea(largest)

        if area < min_area:
            return None

        # Compute bounding box and centroid
        x, y, w, h = cv2.boundingRect(largest)
        cx = x + w // 2   # centroid x in pixels
        cy = y + h // 2   # centroid y in pixels

        # ── Depth estimation from apparent size ───────────────────────
        # Using the pinhole camera model:
        # apparent_size_pixels = (real_size_metres * focal_length) / depth
        # Therefore: depth = (real_size_metres * focal_length) / apparent_pixels
        apparent_pixels = max(w, h)
        if apparent_pixels > 0:
            depth = (real_size * CAMERA_FX) / apparent_pixels
        else:
            depth = 1.0   # fallback

        # ── Back-project to 3D camera coordinates ────────────────────
        # Standard pinhole back-projection:
        # X = (pixel_x - cx) * depth / fx
        # Y = (pixel_y - cy) * depth / fy
        # Z = depth
        X = (cx - CAMERA_CX) * depth / CAMERA_FX
        Y = (cy - CAMERA_CY) * depth / CAMERA_FY
        Z = depth

        # ── Draw annotations on debug image ──────────────────────────
        cv2.rectangle(debug, (x, y), (x + w, y + h), colour, 2)
        cv2.circle(debug,    (cx, cy),                5,      colour, -1)
        cv2.putText(
            debug,
            f"{label} ({cx},{cy}) d={depth:.2f}m",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, colour, 1
        )

        # Log detection
        self.get_logger().info(
            f"{label} detected at pixel ({cx},{cy}) "
            f"→ 3D ({X:.3f}, {Y:.3f}, {Z:.3f})m",
            throttle_duration_sec=1.0
        )

        # ── Build PointStamped message ────────────────────────────────
        point = PointStamped()
        point.header.stamp    = stamp
        point.header.frame_id = "camera_link"
        point.point.x = X
        point.point.y = Y
        point.point.z = Z

        return point


def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
