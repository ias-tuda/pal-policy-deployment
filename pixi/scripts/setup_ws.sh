#!/usr/bin/env bash
# Assemble ws/: links to this repo's portable packages plus pinned public dependencies.
set -euo pipefail
PIXI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(dirname "$PIXI_DIR")"
WS="$PIXI_DIR/ws"
mkdir -p "$WS/src" "$WS/deps" "$WS/config_pkgs"

checkout() {  # name url commit
  local dir="$WS/deps/$1"
  [ -d "$dir/.git" ] || git clone -q "$2" "$dir"
  git -C "$dir" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$dir" fetch -q --tags origin
  git -C "$dir" -c advice.detachedHead=false checkout -q "$3"
}
ROS_CONTROL=https://github.com/ros-controls/ros_control.git
# Message definitions of the Melodic robot. Noetic's have other MD5s, so calls would be rejected.
checkout moveit_msgs https://github.com/ros-planning/moveit_msgs.git f3e95603874670094fb8ca4225a6f4a0d56572c8  # 0.10.1
checkout ros_control_melodic "$ROS_CONTROL" d4986a19352fe785f63d4dcc5e6eefd07019c217  # 0.11.4
checkout ros_control_noetic "$ROS_CONTROL" 6b9fd8b3605e047ae1b925857c92998074c803c4  # 0.20.0
checkout pal_statistics https://github.com/pal-robotics/pal_statistics.git a5b028b8472c7aad6f74dc489e397ad854c514b4  # 1.5.2

for p in pal_gravity_compensation pal_training_ik pal_policy_deployer policy_web_control \
         kangaroo_doctor kangaroo_camera_calibration pal_policy_client; do
  ln -sfn "$REPO/$p" "$WS/src/$p"
done
ln -sfn "$WS/deps/moveit_msgs" "$WS/src/moveit_msgs"
ln -sfn "$WS/deps/ros_control_melodic/controller_manager_msgs" "$WS/src/controller_manager_msgs"
ln -sfn "$WS/deps/pal_statistics/pal_statistics" "$WS/src/pal_statistics"
ln -sfn "$WS/deps/pal_statistics/pal_statistics_msgs" "$WS/src/pal_statistics_msgs"
# Only its launch and config files are used; the plugin itself runs on the robot.
ln -sfn "$REPO/subscriber_controller" "$WS/config_pkgs/subscriber_controller"

# Noetic's command-line tools (Python 3) without the two SwitchController fields that the
# Melodic service does not have (start_asap, timeout).
CM="$WS/src/controller_manager"
NEW="$WS/controller_manager.new"
rm -rf "$NEW" && mkdir -p "$NEW"
cp -r "$WS/deps/ros_control_noetic/controller_manager/"{scripts,src,setup.py} "$NEW/"
rm -f "$NEW"/src/*.cpp
files=("$NEW/scripts/spawner" "$NEW/src/controller_manager/controller_manager_interface.py")
n=$(cat "${files[@]}" | grep -c ', False, 0\.0)' || true)
[ "$n" = 3 ] || { echo "error: expected 3 SwitchController calls to patch, found $n" >&2; exit 1; }
sed -i 's/, False, 0\.0)/)/' "${files[@]}"
cat > "$NEW/package.xml" <<'X'
<package format="2">
  <name>controller_manager</name>
  <version>0.20.0</version>
  <description>ros_control command-line tools, patched to talk to a Melodic controller manager.</description>
  <maintainer email="noreply@example.com">see ros_control</maintainer>
  <license>BSD</license>
  <buildtool_depend>catkin</buildtool_depend>
  <exec_depend>rospy</exec_depend>
  <depend>controller_manager_msgs</depend>
</package>
X
cat > "$NEW/CMakeLists.txt" <<'X'
cmake_minimum_required(VERSION 3.5)
project(controller_manager)
find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()
catkin_install_python(PROGRAMS scripts/controller_manager scripts/spawner scripts/unspawner
  scripts/controller_group DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
X
rm -rf "$CM" && mv "$NEW" "$CM"
echo "workspace ready: $WS"
