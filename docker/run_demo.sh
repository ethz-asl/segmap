#!/bin/bash
# Multi-robot SegMatch / laser_slam demo (IROS 2017, "An online multi-robot SLAM system for 3D
# LiDARs"): KITTI odometry sequence 05 (raw drive 2011_09_30_0018) cut into ROBOTS parts played back
# simultaneously as ROBOTS robots into one segmapper (one laser_slam worker per robot, a central
# SegMatch place recognition and pose-graph back-end). Checks every loop closure against the OXTS
# ground truth, that all robots are merged into one map, and the trajectory error of the merged map.
set -uo pipefail
DATA=${DATA:-/data}
ROBOTS=${ROBOTS:-3}
USE_ODOM=${USE_ODOM:-true}      # true: OXTS odometry prior (upstream KITTI config); false: LiDAR-only ICP odometry
PLAY_RATE=${PLAY_RATE:-1.0}
SETTLE_S=${SETTLE_S:-30}
BAG=$DATA/kitti05_${ROBOTS}robots.bag
GT=$DATA/kitti05_${ROBOTS}robots_gt.csv
OUT=${OUT:-$DATA/out_${ROBOTS}robots_odom-${USE_ODOM}}
mkdir -p "$OUT"

if [ ! -f "$BAG" ] || [ ! -f "$GT" ]; then
  Z=$DATA/2011_09_30_drive_0018_sync_sparse.zip
  if [ ! -f "$DATA/.fetch_done" ]; then
    /segmap_docker/fetch_kitti_drive18.sh "$DATA" && touch "$DATA/.fetch_done" || { echo "[demo] RESULT: FAIL (download)"; exit 1; }
  fi
  echo "[demo] building $BAG from KITTI raw ($ROBOTS robots)"
  python /segmap_docker/kitti_multirobot_bag.py "$Z" "$DATA/2011_09_30_calib.zip" "$BAG.tmp" "$GT" --robots "$ROBOTS" \
    && mv "$BAG.tmp" "$BAG" || { echo "[demo] RESULT: FAIL (bag conversion)"; exit 1; }
fi

echo "[demo] $ROBOTS robots, odometry prior: $USE_ODOM; $(nproc) cpus visible; load: $(cat /proc/loadavg)"
roscore -p "$ROS_MASTER_PORT" > "$OUT/roscore.log" 2>&1 &
CORE=$!
for _ in $(seq 30); do rosparam list >/dev/null 2>&1 && break; sleep 1; done
roslaunch --wait /segmap_docker/segmatch_kitti_multirobot.launch robots:="$ROBOTS" use_odometry:="$USE_ODOM" \
  > "$OUT/segmapper.log" 2>&1 &
LAUNCH=$!
python /segmap_docker/record_trajectories.py "$OUT/trajectories.csv" __name:=trajectory_recorder \
  > "$OUT/recorder.log" 2>&1 &
REC=$!
sleep 8
kill -0 $LAUNCH 2>/dev/null || { tail -n 20 "$OUT/segmapper.log"; echo "[demo] RESULT: FAIL (segmapper did not start)"; exit 1; }
T0=$(date +%s)
echo "[demo] playing $BAG at rate $PLAY_RATE"
rosbag play -q -r "$PLAY_RATE" --clock -d 2 "$BAG" > "$OUT/rosbag_play.log" 2>&1
T1=$(date +%s)
echo "[demo] bag finished after $((T1-T0)) s wall; waiting ${SETTLE_S} s for SegMatch to drain"
sleep "$SETTLE_S"
echo "[demo] load during run: $(cat /proc/loadavg)"
kill -INT $REC; wait $REC
kill -INT $LAUNCH; wait $LAUNCH
kill -INT $CORE; wait $CORE 2>/dev/null
cat "$OUT/recorder.log"
grep -h "linked_workers after" "$OUT/segmapper.log" | tail -n 1 | sed 's/^.*linked_workers/[demo] final linked_workers/'
python /segmap_docker/eval_multirobot.py "$OUT/segmapper.log" "$GT" "$OUT/trajectories.csv" "$ROBOTS"
