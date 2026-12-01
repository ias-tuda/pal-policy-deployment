from distutils.core import setup
from catkin_pkg.python_setup import generate_distutils_setup

setup(**generate_distutils_setup(
    packages=["pal_policy_client", "pal_policy_client.policy", "pal_policy_client.transport"],
    package_dir={"": "src"}))
