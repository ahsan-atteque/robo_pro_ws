from setuptools import setup
import os
from glob import glob

package_name = 'arm_vla'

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
    description='VLA inference and task orchestration nodes',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'vla_inference_node = arm_vla.vla_inference_node:main',
            'task_manager_node  = arm_vla.task_manager_node:main',
        ],
    },
)