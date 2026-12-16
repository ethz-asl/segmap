#!/bin/bash
set -e
ARGS=("$@"); set --          # catkin's setup.bash interprets positional args, so clear them
source /catkin_ws/devel/setup.bash
# ROS master port (each container has its own network namespace); default 11311.
export ROS_MASTER_PORT=${ROS_MASTER_PORT:-11311}
export ROS_MASTER_URI=http://localhost:${ROS_MASTER_PORT}
export ROS_HOSTNAME=localhost
exec "${ARGS[@]}"
