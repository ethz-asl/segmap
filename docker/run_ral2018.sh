#!/bin/bash
# RA-L 2018 experiments (Dube, Gollub et al., "Incremental-Segment-Based Localization in 3-D Point
# Clouds"): the incremental SegMatch pipeline (incremental Euclidean region growing on the dynamic
# voxel grid + incremental partitioned geometric verification) against the batch baseline
# (pcl::extractEuclideanClusters on the whole local map every step + pcl GeometricConsistencyGrouping),
# single robot, played back at PLAY_RATE (1x = real time), per-step timings from the Benchmarker.
#   EXPERIMENT=slam:         "KITTI SLAM", odometry sequence 05 (raw 2011_09_30_drive_0018), loop
#                            closures checked against the OXTS ground truth (eval_multirobot.py).
#   EXPERIMENT=localization: "KITTI localization", sequence 00 (raw 2011_10_03_drive_0027): a target
#                            map is built once from the first MAP_END_S seconds (incremental SegMatch
#                            run on the OXTS odometry, export_target_map service), then the rest of the
#                            drive localizes against it; every localization is checked against the
#                            ground truth (eval_localizations.py).
#   EXPERIMENT=all (default): both.
# Env: METHODS ("incremental batch"), PLAY_RATE (1.0), SETTLE_S (20), MAP_END_S (333, the start
# offset of the upstream kitti_localization.launch), DATA (/data), FETCH_JOBS (16).
set -uo pipefail
DATA=${DATA:-/data}
EXPERIMENT=${EXPERIMENT:-all}
METHODS=${METHODS:-incremental batch}
PLAY_RATE=${PLAY_RATE:-1.0}
SETTLE_S=${SETTLE_S:-20}
MAP_END_S=${MAP_END_S:-333}
OUTROOT=${OUTROOT:-$DATA/ral2018}
mkdir -p "$OUTROOT"
D=/segmap_docker

method_args() {
  case $1 in
    incremental) echo "segmenter:=IncrementalEuclideanDistance recognizer:=Incremental" ;;
    batch)       echo "segmenter:=SimpleEuclideanDistance recognizer:=Simple" ;;
    partitioned) echo "segmenter:=IncrementalEuclideanDistance recognizer:=Partitioned" ;;
    batchseg)    echo "segmenter:=SimpleEuclideanDistance recognizer:=Incremental" ;;
    *) echo "unknown method $1" >&2; return 1 ;;
  esac
}

# run_segmapper MODE METHOD BAG OUT [extra roslaunch args...]
run_segmapper() {
  local mode=$1 method=$2 bag=$3 out=$4; shift 4
  mkdir -p "$out"; rm -rf "$out/bench"
  roscore -p "$ROS_MASTER_PORT" > "$out/roscore.log" 2>&1 &
  local core=$!
  for _ in $(seq 30); do rosparam list >/dev/null 2>&1 && break; sleep 1; done
  # shellcheck disable=SC2046
  roslaunch --wait $D/segmatch_kitti_ral2018.launch mode:="$mode" $(method_args "$method") \
    bench_dir:="$out/bench" "$@" > "$out/segmapper.log" 2>&1 &
  local launch=$!
  python $D/record_trajectories.py "$out/trajectories.csv" __name:=trajectory_recorder > "$out/recorder.log" 2>&1 &
  local rec=$!
  local lrec=
  if [ "$mode" = localization ]; then
    python $D/record_localizations.py "$out/localizations.csv" > "$out/loc_recorder.log" 2>&1 &
    lrec=$!
  fi
  sleep 8
  if [ "$mode" = localization ]; then
    # wait until the target map is loaded and segmented
    for _ in $(seq 600); do grep -q "Loading target cloud\|Loading cloud" "$out/segmapper.log" && break; sleep 1; done
    sleep 5
  fi
  kill -0 $launch 2>/dev/null || { tail -n 20 "$out/segmapper.log"; echo "[ral2018] segmapper did not start"; return 1; }
  local t0; t0=$(date +%s)
  echo "[ral2018] $mode / $method: playing $(basename "$bag") at rate $PLAY_RATE"
  rosbag play -q -r "$PLAY_RATE" --clock -d 2 "$bag" > "$out/rosbag_play.log" 2>&1
  echo "[ral2018] bag finished after $(( $(date +%s) - t0 )) s wall; waiting ${SETTLE_S} s"
  sleep "$SETTLE_S"
  if [ -n "${EXPORT_MAP_TO:-}" ]; then
    local srv; srv=$(rosservice list | grep export_target_map | head -n 1)
    rosservice call "$srv" > "$out/export.log" 2>&1
    sleep 2
    local csv; csv=$(ls -t /tmp/online_matcher/run_*_segments.csv | head -n 1)
    python $D/target_map_to_pcd.py "$csv" "$EXPORT_MAP_TO"
  fi
  [ -n "$lrec" ] && kill -INT $lrec
  kill -INT $rec; wait $rec
  kill -INT $launch; wait $launch
  [ -n "$lrec" ] && wait $lrec
  kill -INT $core; wait $core 2>/dev/null
  return 0
}

STATUS=0
if [ "$EXPERIMENT" = slam ] || [ "$EXPERIMENT" = all ]; then
  BAG=$DATA/kitti05_1robots.bag; GT=$DATA/kitti05_1robots_gt.csv
  if [ ! -f "$BAG" ] || [ ! -f "$GT" ]; then
    if [ ! -f "$DATA/.fetch_done" ]; then
      $D/fetch_kitti_drive18.sh "$DATA" && touch "$DATA/.fetch_done" || { echo "[ral2018] RESULT: FAIL (download)"; exit 1; }
    fi
    python $D/kitti_multirobot_bag.py "$DATA/2011_09_30_drive_0018_sync_sparse.zip" "$DATA/2011_09_30_calib.zip" \
      "$BAG.tmp" "$GT" --robots 1 && mv "$BAG.tmp" "$BAG" || { echo "[ral2018] RESULT: FAIL (bag)"; exit 1; }
  fi
  for m in $METHODS; do
    OUT=$OUTROOT/slam_$m
    run_segmapper slam "$m" "$BAG" "$OUT" || STATUS=1
    # single robot: segmapper publishes .../trajectory without the na0 prefix that eval expects
    sed -i '/na[0-9]/!s#^\([^,]*\)/trajectory,#\1/na0/trajectory,#' "$OUT/trajectories.csv"
    python $D/eval_multirobot.py "$OUT/segmapper.log" "$GT" "$OUT/trajectories.csv" 1 > "$OUT/eval.txt" 2>&1
    grep -E "loop closures:|RESULT" "$OUT/eval.txt" | sed "s/^\[demo\]/[ral2018] slam $m:/"
  done
fi

if [ "$EXPERIMENT" = localization ] || [ "$EXPERIMENT" = all ]; then
  Z=$DATA/2011_10_03_drive_0027_sync_sparse.zip
  if [ ! -f "$DATA/.fetch27_done" ]; then
    $D/fetch_kitti_drive27.sh "$DATA" && touch "$DATA/.fetch27_done" || { echo "[ral2018] RESULT: FAIL (download)"; exit 1; }
  fi
  SPLIT=$(python - "$Z" "$MAP_END_S" <<'PY'
import sys, zipfile
sys.path.insert(0, '/segmap_docker')
from kitti_multirobot_bag import parse_stamp
z = zipfile.ZipFile(sys.argv[1])
st = [parse_stamp(l) for l in z.read('2011_10_03/2011_10_03_drive_0027_sync/velodyne_points/timestamps.txt').decode().splitlines() if l.strip()]
print(next(i for i, s in enumerate(st) if (s - st[0]) * 1e-9 >= float(sys.argv[2])))
PY
)
  echo "[ral2018] KITTI 00: target map from scans [0, $SPLIT), localization on scans [$SPLIT, end)"
  MAPBAG=$DATA/kitti00_map_0-$SPLIT.bag; LOCBAG=$DATA/kitti00_loc_$SPLIT-end.bag
  [ -f "$MAPBAG" ] || { python $D/kitti_multirobot_bag.py "$Z" "$DATA/2011_10_03_calib.zip" "$MAPBAG.tmp" "$DATA/kitti00_map_gt.csv" \
      --robots 1 --drive 2011_10_03_drive_0027 --last-scan "$SPLIT" --keep-frame && mv "$MAPBAG.tmp" "$MAPBAG"; }
  [ -f "$LOCBAG" ] || { python $D/kitti_multirobot_bag.py "$Z" "$DATA/2011_10_03_calib.zip" "$LOCBAG.tmp" "$DATA/kitti00_loc_gt.csv" \
      --robots 1 --drive 2011_10_03_drive_0027 --first-scan "$SPLIT" --keep-frame && mv "$LOCBAG.tmp" "$LOCBAG"; }
  MAP=$DATA/kitti00_target_map_0-$SPLIT.pcd
  if [ ! -f "$MAP" ]; then
    echo "[ral2018] building the target map (incremental SLAM run on scans [0, $SPLIT))"
    EXPORT_MAP_TO=$MAP run_segmapper slam incremental "$MAPBAG" "$OUTROOT/map_build" odometry_only:=true || STATUS=1
    sed -i '/na[0-9]/!s#^\([^,]*\)/trajectory,#\1/na0/trajectory,#' "$OUTROOT/map_build/trajectories.csv"
    [ -f "$MAP" ] || { echo "[ral2018] RESULT: FAIL (target map)"; exit 1; }
  fi
  for m in $METHODS; do
    run_segmapper localization "$m" "$LOCBAG" "$OUTROOT/loc_$m" target_cloud:="$MAP" || STATUS=1
    python $D/eval_localizations.py "$OUTROOT/loc_$m/localizations.csv" "$DATA/kitti00_loc_gt.csv" \
      "$OUTROOT/map_build/trajectories.csv" "$DATA/kitti00_map_gt.csv" > "$OUTROOT/loc_$m/eval.txt" 2>&1
    sed "s/^/[ral2018] localization $m: /" "$OUTROOT/loc_$m/eval.txt"
  done
fi

python $D/ral2018_compare.py "$OUTROOT" $METHODS || STATUS=1
[ $STATUS -eq 0 ] || echo "[ral2018] some runs failed"
