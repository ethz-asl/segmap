#!/bin/bash
# Download only the OXTS + Velodyne members of KITTI raw 2011_09_30_drive_0018_sync.zip (11.3 GB)
# into a sparse file of the same size (~5.5 GB actually written), plus the calibration zip.
# The images (bytes 1.6 MB .. 5.79 GB of the zip) are skipped with HTTP range requests.
# The Velodyne range is fetched in 64 MB chunks over FETCH_JOBS parallel connections (the S3 bucket
# served only ~0.2 MB/s per connection here); finished chunks are remembered, so a rerun resumes.
# usage: fetch_kitti_drive18.sh <out_dir>
set -euo pipefail
OUT=${1:-/data}
JOBS=${FETCH_JOBS:-16}
mkdir -p "$OUT/.chunks"
BASE=https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data
U=$BASE/2011_09_30_drive_0018/2011_09_30_drive_0018_sync.zip
Z=$OUT/2011_09_30_drive_0018_sync_sparse.zip
SIZE=11320688364
VELO_START=5792131851   # first local header of .../velodyne_points/ (stored, contiguous to EOF)
OXTS_END=1700000        # oxts/ members are the first ~1.6 MB of the zip
CHUNK=67108864
[ -f "$OUT/2011_09_30_calib.zip" ] || curl -fsSL -o "$OUT/2011_09_30_calib.zip" $BASE/2011_09_30_calib.zip
[ -f "$Z" ] || truncate -s $SIZE "$Z"
if [ ! -f "$OUT/.chunks/oxts" ]; then
  echo "[fetch] oxts range"
  curl -fsSL --retry 5 -r 0-$OXTS_END "$U" | dd of="$Z" conv=notrunc bs=1M iflag=fullblock status=none
  touch "$OUT/.chunks/oxts"
fi
fetch_chunk() {
  local a=$1 b=$(( $1 + CHUNK - 1 ))
  [ $b -ge $SIZE ] && b=$(( SIZE - 1 ))
  [ -f "$OUT/.chunks/$a" ] && return 0
  for try in 1 2 3 4 5; do
    if curl -fsSL -r $a-$b "$U" | dd of="$Z" seek=$a oflag=seek_bytes conv=notrunc iflag=fullblock bs=1M status=none; then
      touch "$OUT/.chunks/$a"; return 0
    fi
    echo "[fetch] chunk $a failed (try $try)" >&2; sleep 5
  done
  return 1
}
export -f fetch_chunk
export OUT U Z SIZE CHUNK
N=$(( (SIZE - VELO_START + CHUNK - 1) / CHUNK ))
echo "[fetch] velodyne range (~5.5 GB) in $N chunks, $JOBS connections ..."
seq $VELO_START $CHUNK $(( SIZE - 1 )) | xargs -P "$JOBS" -I{} bash -o pipefail -c 'fetch_chunk {}'
[ "$(ls "$OUT/.chunks" | wc -l)" -eq $(( N + 1 )) ] || { echo "[fetch] incomplete"; exit 1; }
echo "[fetch] done: $Z"
