# Online multi-robot SLAM with SegMatch for 3D LiDARs (Dube et al., IROS 2017, "An online
# multi-robot SLAM system for 3D LiDARs"), from ethz-asl/segmatch (now ethz-asl/segmap). The
# segmapper node runs one laser_slam worker per robot (ICP LiDAR odometry + pose graph), a central
# SegMatch place recognition (incremental Euclidean segmentation, eigenvalue-based segment
# descriptors, kNN matching, incremental geometric verification) and one incremental pose graph
# (GTSAM) that links the robots' trajectories through inter-robot loop closures.
# This image builds ONLY that non-neural pipeline: TensorFlow / CNN descriptors (segmappy, RSS 2018
# and later, not part of this paper) are NOT built; tf_graph_executor is replaced by a stub
# (docker/stubs/tf_graph_executor) that aborts if called. ROS 1 Melodic, CPU only.
#
# Build (from the repo root):
#   docker build --progress=plain -t osrr/ethz-asl__segmatch:demo .
#
# Data: the authors' demo bag (segmap_data, robotics.ethz.ch) is no longer downloadable.
# docker/fetch_kitti_drive18.sh downloads only the Velodyne + OXTS members of KITTI raw
# 2011_09_30_drive_0018_sync.zip (= KITTI odometry sequence 05) with HTTP range requests (~5.5 GB)
# and docker/kitti_multirobot_bag.py cuts the sequence into ROBOTS parts that are re-stamped and
# played back simultaneously, each robot in its own odometry frame (/na<i>/velodyne_points,
# tf na<i>/world -> na<i>/velodyne). Both run automatically if the bag is missing (mount a host
# dir with >= 12 GB free on /data, writable by uid 1000).
#
# Demo (headless, ~96 s of playback for 3 robots; prints every loop closure checked against the
# OXTS ground truth, the robot groups after merging, the ATE of the merged map and timings):
#   docker run --rm --cpus=6 --name osrr_segmatch -e ROS_DOMAIN_ID=1 -e ROS_MASTER_PORT=11311 \
#       -v /path/to/cache:/data osrr/ethz-asl__segmatch:demo
#   (env: ROBOTS=3, USE_ODOM=true|false (false = LiDAR-only ICP odometry), PLAY_RATE=1.0,
#    SETTLE_S=30, TRANS_TOL_M=3, ROT_TOL_DEG=10, PASS_MAX_ATE_M=5.0)
# PASS = no false loop closure, all robots merged into one map by true inter-robot loop closures,
# and joint ATE RMSE of the merged map <= PASS_MAX_ATE_M.
# RA-L 2018 experiments ("Incremental-Segment-Based Localization in 3-D Point Clouds"): incremental
# vs batch segmentation + geometric verification, single robot, per-step runtimes (paper Table II):
#   docker run --rm --cpus=6 --name osrr_segmatch_ral -e ROS_DOMAIN_ID=1 -v /path/to/cache:/data \
#       osrr/ethz-asl__segmatch:demo /segmap_docker/run_ral2018.sh
#   (env: EXPERIMENT=all|slam|localization, METHODS="incremental batch", PLAY_RATE=1.0, MAP_END_S=333;
#    slam = KITTI 05 loop closures, localization = KITTI 00 (raw drive 0027, ~8.8 GB more by HTTP
#    range, docker/fetch_kitti_drive27.sh) against a target map built from its first 333 s)
# Unit tests of the segmatch library (gtest):
#   docker run --rm --cpus=6 --user root osrr/ethz-asl__segmatch:demo /segmap_docker/run_tests.sh

FROM ros:melodic-perception-bionic

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
        python-wstool python-catkin-tools python-yaml git curl ca-certificates unzip \
        autoconf automake libtool dh-autoreconf doxygen libtbb-dev libboost-all-dev \
        libpcl-dev ros-melodic-cmake-modules ros-melodic-tf ros-melodic-tf-conversions \
        ros-melodic-eigen-conversions ros-melodic-pcl-ros ros-melodic-pcl-conversions \
        ros-melodic-rosbag ros-melodic-visualization-msgs ros-melodic-nav-msgs \
        ros-melodic-interactive-markers python-numpy \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /catkin_ws
# Only the SegMatch C++ packages; segmappy (TensorFlow training) and tf_graph_executor are left out.
COPY segmatch     /catkin_ws/src/segmap/segmatch
COPY segmatch_ros /catkin_ws/src/segmap/segmatch_ros
COPY segmapper    /catkin_ws/src/segmap/segmapper
COPY dependencies.rosinstall /tmp/segmap.rosinstall
COPY docker/stubs /catkin_ws/src/stubs
COPY tf_graph_executor/include /catkin_ws/src/stubs/tf_graph_executor/include

# Upstream rosinstall minus tensorflow_ros_cpp (CNN only) and pcl_catkin (replaced by a stub that
# exports the system PCL 1.8.1). laser_slam is unpinned upstream: pinned here to its last commit.
RUN python - <<'PY'
import yaml
d = yaml.safe_load(open('/tmp/segmap.rosinstall'))
d = [e for e in d if e['git']['local-name'] not in ('tensorflow_ros_cpp', 'pcl_catkin')]
for e in d:
    if e['git']['local-name'] == 'laser_slam':
        e['git']['version'] = '4aabe54'
yaml.safe_dump(d, open('/tmp/deps.rosinstall', 'w'))
PY
RUN cd src && wstool init . /tmp/deps.rosinstall && wstool update -j3 \
    && for d in */; do (cd $d && [ -d .git ] && echo "$d $(git rev-parse --short HEAD)"); done | tee /catkin_ws/dep_commits.txt \
    && touch laser_slam/laser_slam_tools/CATKIN_IGNORE

ENV MAKEFLAGS=-j3
# 1) third-party dependencies (gtsam, libpointmatcher, laser_slam, ...), cached separately.
RUN source /opt/ros/melodic/setup.bash \
    && catkin init && catkin config --extend /opt/ros/melodic --merge-devel \
        --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && catkin build --no-status -j3 laser_slam_ros libpointmatcher_ros gtsam_catkin pcl_catkin \
        tf_graph_executor doxygen_catkin glog_catkin minkindr eigen_catkin
# 2) SegMatch packages. Logging-only patch of the (cloned, not upstream-tracked) laser_slam
#    back-end: print each loop closure's relative pose a_T_a_b so that run_demo.sh can check it
#    against the ground truth (the upstream log line only gives the two timestamps).
RUN sed -i 's|^\(\s*\)LOG(INFO) << "Creating loop closure factor.";|\1LOG(INFO) << "[replication] loop closure track_a: " << loop_closure.track_id_a << " track_b: " << loop_closure.track_id_b << " time_a_ns: " << loop_closure.time_a_ns << " time_b_ns: " << loop_closure.time_b_ns << " a_T_a_b: " << updated_loop_closure.T_a_b.getTransformationMatrix().format(Eigen::IOFormat(Eigen::FullPrecision, Eigen::DontAlignCols, " ", " "));\n&|' \
        src/laser_slam/laser_slam/src/incremental_estimator.cpp \
    && grep -n "replication" src/laser_slam/laser_slam/src/incremental_estimator.cpp
RUN source /opt/ros/melodic/setup.bash \
    && (catkin build --no-status -j3 segmapper \
        || (cat /catkin_ws/logs/segmatch/build.*.log | tail -n 80; exit 1)) \
    && ls /catkin_ws/devel/lib/segmapper/segmapper_node

COPY docker /segmap_docker
RUN chmod +x /segmap_docker/*.sh /segmap_docker/*.py
# non-root user (uid 1000, owner of the mounted /data); run_tests.sh needs --user root
RUN useradd -m -u 1000 segmap
USER segmap
ENTRYPOINT ["/segmap_docker/entrypoint.sh"]
CMD ["/segmap_docker/run_demo.sh"]
