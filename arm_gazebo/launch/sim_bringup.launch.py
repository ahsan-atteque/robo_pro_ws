import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    pkg_gazebo = get_package_share_directory("arm_gazebo")

    robot_description_content = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]),
        " ",
        PathJoinSubstitution([
            FindPackageShare("arm_description"),
            "urdf", "arm.urdf.xacro"
        ])
    ])

    robot_description = {
        "robot_description": ParameterValue(
            robot_description_content, value_type=str)
    }

    world_path = os.path.join(pkg_gazebo, "worlds", "arm_workspace.sdf")
    rviz_path = os.path.join(pkg_gazebo, "config", "arm_sim.rviz")
    ctrl_yaml = os.path.join(pkg_gazebo, "config", "ros2_controllers.yaml")

    # 1. Gazebo
    gz_sim = ExecuteProcess(
        cmd=["gz", "sim", "-r", world_path],
        output="screen"
    )

    # 2. Robot state publisher
    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[robot_description, {"use_sim_time": True}],
        output="screen"
    )

    # 3. Static transform: world -> base_link
    # This fixes the missing world frame in TF so RViz2 can render
    # the full robot starting from the world origin
    static_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_tf_world_base",
        arguments=["0", "0", "0", "0", "0", "0", "world", "base_link"],
        parameters=[{"use_sim_time": True}],
        output="screen"
    )

    # 4. Spawn arm
    spawn = TimerAction(period=2.0, actions=[
        Node(
            package="ros_gz_sim",
            executable="create",
            arguments=[
                "-name", "arm_robot",
                "-topic", "/robot_description",
                "-x", "0.0",
                "-y", "0.0",
                "-z", "0.42",
            ],
            output="screen"
        )
    ])

    # 5. Controller manager
    ctrl_manager = TimerAction(period=3.0, actions=[
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            name="controller_manager",
            parameters=[
                robot_description,
                ctrl_yaml,
                {"use_sim_time": True}
            ],
            output="screen"
        )
    ])

    # 6. Clock bridge only — remove joint_state bridge to avoid QoS conflict
    bridge = TimerAction(period=4.0, actions=[
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="ros_gz_bridge",
            arguments=[
                "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            ],
            parameters=[{"use_sim_time": True}],
            output="screen"
        )
    ])

    # 7. Camera bridge
    image_bridge = TimerAction(period=4.0, actions=[
        Node(
            package="ros_gz_image",
            executable="image_bridge",
            name="ros_gz_image_bridge",
            arguments=["/gz/overhead_camera"],
            remappings=[("/gz/overhead_camera", "/camera/image_raw")],
            parameters=[{"use_sim_time": True}],
            output="screen"
        )
    ])

    # 8. Load controllers
    load_jsb = TimerAction(period=6.0, actions=[
        ExecuteProcess(
            cmd=["ros2", "control", "load_controller",
                 "--set-state", "active", "joint_state_broadcaster"],
            output="screen"
        )
    ])

    load_arm = TimerAction(period=7.0, actions=[
        ExecuteProcess(
            cmd=["ros2", "control", "load_controller",
                 "--set-state", "active", "arm_controller"],
            output="screen"
        )
    ])

    load_grip = TimerAction(period=8.0, actions=[
        ExecuteProcess(
            cmd=["ros2", "control", "load_controller",
                 "--set-state", "active", "gripper_controller"],
            output="screen"
        )
    ])

    # 9. RViz2
    rviz = TimerAction(period=5.0, actions=[
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_path] if os.path.exists(rviz_path) else [],
            parameters=[{"use_sim_time": True}],
            output="screen"
        )
    ])

    return LaunchDescription([
        gz_sim,
        rsp,
        static_tf,
        spawn,
        ctrl_manager,
        bridge,
        image_bridge,
        load_jsb,
        load_arm,
        load_grip,
        rviz,
    ])
