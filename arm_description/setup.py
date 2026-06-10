from setuptools import setup
import os
from glob import glob

package_name = 'arm_description'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        # Required by every ROS 2 Python package — registers with ament index
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

        # Install the urdf/ directory so launch files can find it at runtime
        (os.path.join('share', package_name, 'urdf'),
            glob('urdf/*.urdf.xacro') + glob('urdf/*.urdf')),

        # Install config files
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='you@email.com',
    description='URDF and meshes for the arm robot',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            # No executable nodes in this package — it is data only
        ],
    },
)