#!/bin/bash
# Build and run the segmatch gtest suite (segmentation, geometric verification, voxel grid ...).
cd /catkin_ws && source /opt/ros/melodic/setup.bash
catkin build --no-status -j3 segmatch --no-deps --catkin-make-args run_tests 2>&1 | tail -n 40
source devel/setup.bash
catkin_test_results build/segmatch
