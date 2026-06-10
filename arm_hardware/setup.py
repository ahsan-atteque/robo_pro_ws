from setuptools import setup
import os
from glob import glob

package_name = 'arm_hardware'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='you@email.com',
    description='Camera and servo controller nodes',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            # Each line registers one executable:
            # 'executable_name = package_name.module_name:main_function'
            'camera_node          = arm_hardware.camera_node:main',
            'servo_controller_node= arm_hardware.servo_controller_node:main',
            'gripper_action_server= arm_hardware.gripper_action_server:main',
            'pick_and_place_node   = arm_hardware.pick_and_place_node:main',
            'object_detection_node = arm_hardware.object_detection_node:main',
            'closed_loop_pick_place = arm_hardware.closed_loop_pick_place:main',
        ],
    },
)
