from setuptools import setup
import os
from glob import glob

package_name = 'arm_gazebo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

        # Install world SDF files
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*.sdf')),

        # Install launch files
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.py')),

        # Install RViz config
        (os.path.join('share', package_name, 'config'),
            glob('config/*.rviz') + glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='you@email.com',
    description='Gazebo simulation world and launch files',
    license='Apache-2.0',
    entry_points={'console_scripts': []},
)