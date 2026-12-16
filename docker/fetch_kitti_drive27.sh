#!/bin/bash
# Download only the OXTS + Velodyne members of KITTI raw 2011_10_03_drive_0027_sync.zip (18.3 GB;
# = KITTI odometry sequence 00) into a sparse file of the same size (~8.8 GB actually written), plus
# the calibration zip. Same method as fetch_kitti_drive18.sh: the images are skipped with HTTP range
# requests and the Velodyne range is fetched in 64 MB chunks over FETCH_JOBS parallel connections;
# finished chunks are remembered, so a rerun resumes.
# usage: fetch_kitti_drive27.sh <out_dir>
set -euo pipefail
OUT=${1:-/data}
JOBS=${FETCH_JOBS:-16}
mkdir -p "$OUT/.chunks27"
BASE=https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data
U=$BASE/2011_10_03_drive_0027/2011_10_03_drive_0027_sync.zip
Z=$OUT/2011_10_03_drive_0027_sync_sparse.zip
SIZE=18349607637
VELO_START=9511689096   # first local header of .../velodyne_points/ (stored, contiguous to EOF)
OXTS_END=2700000        # oxts/ members are the first ~2.6 MB of the zip
CHUNK=67108864
[ -f "$OUT/2011_10_03_calib.zip" ] || curl -fsSL -o "$OUT/2011_10_03_calib.zip" $BASE/2011_10_03_calib.zip
[ -f "$Z" ] || truncate -s $SIZE "$Z"
if [ ! -f "$OUT/.chunks27/oxts" ]; then
  echo "[fetch] oxts range"
  curl -fsSL --retry 5 -r 0-$OXTS_END "$U" | dd of="$Z" conv=notrunc bs=1M iflag=fullblock status=none
  touch "$OUT/.chunks27/oxts"
fi
fetch_chunk() {
  local a=$1 b=$(( $1 + CHUNK - 1 ))
  [ $b -ge $SIZE ] && b=$(( SIZE - 1 ))
  [ -f "$OUT/.chunks27/$a" ] && return 0
  for try in 1 2 3 4 5; do
    if curl -fsSL -r $a-$b "$U" | dd of="$Z" seek=$a oflag=seek_bytes conv=notrunc iflag=fullblock bs=1M status=none; then
      touch "$OUT/.chunks27/$a"; return 0
    fi
    echo "[fetch] chunk $a failed (try $try)" >&2; sleep 5
  done
  return 1
}
export -f fetch_chunk
export OUT U Z SIZE CHUNK
N=$(( (SIZE - VELO_START + CHUNK - 1) / CHUNK ))
echo "[fetch] velodyne range (~8.8 GB) in $N chunks, $JOBS connections ..."
seq $VELO_START $CHUNK $(( SIZE - 1 )) | xargs -P "$JOBS" -I{} bash -o pipefail -c 'fetch_chunk {}'
[ "$(ls "$OUT/.chunks27" | wc -l)" -eq $(( N + 1 )) ] || { echo "[fetch] incomplete"; exit 1; }
echo "[fetch] done: $Z"
