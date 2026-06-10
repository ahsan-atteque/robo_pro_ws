import rclpy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

rclpy.init()
node = rclpy.create_node('checker')
bridge = CvBridge()

def cb(msg):
    frame = bridge.imgmsg_to_cv2(msg, 'bgr8')
    print('Shape:', frame.shape)
    print('Min:', frame.min(), 'Max:', frame.max(), 'Mean:', frame.mean())
    print('Non-zero pixels:', np.count_nonzero(frame))
    cv2.imwrite('/tmp/camera_frame.png', frame)
    print('Saved to /tmp/camera_frame.png')
    node.destroy_node()
    rclpy.shutdown()

node.create_subscription(Image, '/camera/image_raw', cb, 10)
rclpy.spin(node)
