from glob import glob

from setuptools import find_packages, setup

package_name = 'roomscout_autonomy'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/urdf', glob('urdf/*')),
        ('share/' + package_name + '/tools',
         ['test/analyze_run.py', 'test/run_report.py', 'test/run_video.py',
          'test/reach_report.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='redoc',
    maintainer_email='neptotechnologies@gmail.com',
    description='RoomScout: safe autonomous room mapping (Mean Mechanics, IIT Gandhinagar)',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'safety_node = roomscout_autonomy.safety_node:main',
            'explorer_node = roomscout_autonomy.explorer_node:main',
            'mission_node = roomscout_autonomy.mission_node:main',
            'clearance_logger = roomscout_autonomy.clearance_logger:main',
            'world_gen = roomscout_autonomy.world_gen:main',
            'graph_snapshot = roomscout_autonomy.graph_snapshot:main',
        ],
    },
)
