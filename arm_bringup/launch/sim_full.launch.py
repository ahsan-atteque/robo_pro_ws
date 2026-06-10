# arm_bringup/launch/sim_full.launch.py
# Convenience launcher — starts sim + VLA nodes together
# Usage: ros2 launch arm_bringup sim_full.launch.py

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('arm_gazebo'),
                'launch', 'sim_bringup.launch.py'
            )
        )
    )

    # VLA and task manager start after sim is up
    vla_node = TimerAction(period=8.0, actions=[
        Node(
            package='arm_vla',
            executable='vla_inference_node',
            name='vla_inference_node',
            parameters=[{
                'model_id':     'openvla/openvla-7b',
                'device':       'cuda',
                'torch_dtype':  'float16',
                'load_in_4bit': False,
            }],
            output='screen'
        )
    ])

    task_node = TimerAction(period=8.0, actions=[
        Node(
            package='arm_vla',
            executable='task_manager_node',
            name='task_manager_node',
            output='screen'
        )
    ])

    return LaunchDescription([
        sim_launch,
        vla_node,
        task_node,
    ])
