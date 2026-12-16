---
venue: RAL
year: 2018
repo: ethz-asl__segmatch
url: https://github.com/ethz-asl/segmatch
commit: 7b9b258
paper: Incremental-Segment-Based Localization in 3-D Point Clouds
languages: C++, Python (segmappy, TensorFlow, not used)
ros: ROS 1 Melodic
upstream_docker: none
replication_files: "Dockerfile, docker/ (IROS 2017 files plus run_ral2018.sh, segmatch_kitti_ral2018.launch, fetch_kitti_drive27.sh, record_localizations.py, target_map_to_pcd.py, eval_localizations.py, ral2018_compare.py; kitti_multirobot_bag.py extended with --drive/--first-scan/--last-scan/--keep-frame)"
base_image: ros:melodic-perception-bionic
gpu_required: "no"
data: downloaded KITTI raw 2011_09_30_drive_0018 (seq. 05, 5.5 GB) and 2011_10_03_drive_0027 (seq. 00, 8.8 GB), Velodyne + OXTS members only, by parallel HTTP range requests, plus calib; converted to single-robot bags; seq. 00 target map rebuilt (the authors' segmap_data server is dead)
demo: "run_ral2018.sh: incremental vs batch SegMatch (segmenter + geometric verification) on KITTI SLAM (seq. 05 loop closures) and KITTI localization (seq. 00, second part against a target map built from its first 333 s), real-time playback, per-step runtimes vs paper Table II, every loop closure / localization checked against OXTS ground truth"
run_command: docker build --progress=plain -t osrr/ethz-asl__segmatch:demo . && docker run --rm --cpus=6 --name osrr_segmatch_ral -e ROS_DOMAIN_ID=1 -v <data>:/data osrr/ethz-asl__segmatch:demo /segmap_docker/run_ral2018.sh
result: partial
result_detail: "KITTI localization (seq. 00): total 36.0 vs 241.4 ms per step, x6.7 (paper 61.2 vs 542.1, x8.9); segmentation x23.4 (paper x9.6), recognition x13.7 (x14.2); 507 vs 198 localizations, all true (0.6 m mean residual); gap between localizations <= 1.5 m in 99% vs 19% (paper >90% vs <10%). KITTI SLAM (seq. 05): 44.7 vs 228.3 ms, x5.1 (paper x7.1); 144 vs 21 loop closures, 0 false (batch SLAM path of HEAD lacks segment association: 0 closures at 0.4x). Batch voxel-grid baseline no longer in the code (both use the DVG); IROS 2017 default demo still PASS"
fixes: "single-robot runs need explicit na0 topic/frames (segmapper prefixes only with >1 robot); target map drive27_target_map.pcd unavailable -> rebuilt from the first 333 s of seq. 00 with the export_target_map service, mapping on OXTS odometry only (no ICP factors, negligible loop-closure weight) so that map and localization share the ground-truth frame (a first map from full SLAM drifted up to 58 m from OXTS); localization correctness from the /segmatch/segment_matches markers (consecutive duplicate markers removed)"
image_size: 2.87 GB
build_minutes: 17
work_minutes: 120
date: "2026-12-16"
---

## Summary

The RA-L 2018 paper makes SegMatch incremental. It keeps a dynamic voxel grid (DVG) as local
map, grows Euclidean (or smoothness) regions only from new points, so it can track segment IDs,
and checks geometric consistency incrementally (partitioned consistency graph, cached
correspondences, maximum clique). Its claim (Table II, Fig. 8): on KITTI the incremental pipeline
is 7-9x faster per step than the batch PCL baseline and runs at the sensor rate, so it localizes
much more often.

The repository HEAD (7b9b258, now ethz-asl/segmap) still contains both implementations behind
parameters: `segmenter_type` `IncrementalEuclideanDistance` / `SimpleEuclideanDistance`
(`pcl::extractEuclideanClusters` on the whole local map) and `recognizer_type` `Incremental` /
`Simple` (`pcl::GeometricConsistencyGrouping`). I reused the Docker image of the IROS 2017
replication of the same repository, and added a second entry point (`run_ral2018.sh`) that runs
the paper's two KITTI experiments with both pipelines, at real time, on 6 CPUs of an i7-11800H.
It compares the per-step runtimes with Table II and checks every loop closure / localization
against the OXTS ground truth. The powerplant experiment uses TRADR data that is not public.

Results:

- KITTI localization (seq. 00): the incremental pipeline takes 36.0 ms per step against 241.4 ms
  for batch (x6.7; paper 61.2 against 542.1 ms, x8.9). It processes 9.7 steps/s (sensor 10 Hz)
  against 4.1. It localized 507 times against 198, all correct for both. The distance between
  successive localizations is <= 1.5 m in 99% of the gaps against 19% for batch (paper: more than
  90% against less than 10%).
- KITTI SLAM (seq. 05): 44.7 ms against 228.3 ms (x5.1; paper x7.1). 144 loop closures against
  21, none false. The batch SLAM path of HEAD has no segment association, so its closure count
  is not a fair baseline: it found 0 closures in a slower 0.4x run.
- Per module: segmentation x19-23 (paper x9-10), recognition x12-14 (paper x12-14). The absolute
  times are about 2x lower than the paper's on both sides (newer CPU).
- The paper's batch voxel filtering (`pcl::VoxelGrid`, 57-70 ms, x13-17) no longer exists in the
  code: both pipelines use the DVG here. The total speedups are therefore lower than the paper's,
  and the gap is accounted for by that missing component.

Nothing is learned in this paper (eigenvalue features, kNN matching), so nothing was trained.

## Repository

- Same code as the IROS 2017 replication (`docker/REPLICATION_LOG_IROS2017.md`) and the earlier
  ICRA 2017 OSRR replication.
- Incremental parts of this paper: `segmatch/include/segmatch/dynamic_voxel_grid.hpp`,
  `segmenters/incremental_segmenter.hpp`, `normal_estimators/incremental_normal_estimator`,
  `recognizers/{partitioned,incremental}_geometric_consistency_recognizer`. Batch baselines:
  `segmenters/euclidean_segmenter.hpp`, `recognizers/geometric_consistency_recognizer`.
- Configs: `segmapper/launch/kitti/kitti_loop_closure.yaml` (SLAM) and `kitti_localization.yaml`
  (localization against `~/.segmap/kitti/drive27_target_map.pcd`, bag played from 333 s). Both
  files and the bag come from the dead segmap_data server.
- Upstream parameters vs the paper's Table I: local map radius 50 m, DVG 0.1 m, 1 point per voxel,
  growing radius 0.2 m, consistency resolution 0.4 m: same. The minimum clique size is
  `min_cluster_size: 6` (the paper says T = 5).
- Timings come from the built-in laser_slam `Benchmarker`. It writes per-step files to
  `results_directory`, and the launch file redirects them to the run's output directory.

## Steps

1. Paper: author copy from tisl.cs.utoronto.ca. I read Table I/II/III, Section IV and Fig. 8.
2. The IROS 2017 replication files were already in the clone. The image built unchanged (17 min,
   gtsam ~10 min). I re-downloaded KITTI drive 0018 (seq. 05) with its range fetcher. I also wrote
   `fetch_kitti_drive27.sh` for drive 0027 (seq. 00): Velodyne range from byte 9 511 689 096 to
   EOF, found by reading the zip64 central directory. Both downloads ran in parallel (16
   connections each, 3-5 MB/s total, ~70 min).
3. `segmatch_kitti_ral2018.launch`: single robot, `mode:=slam|localization`, `segmenter:=`,
   `recognizer:=`, `bench_dir:=`, `target_cloud:=`. `kitti_multirobot_bag.py` gained `--drive`,
   `--first-scan/--last-scan` and `--keep-frame` (stay in the drive's GT frame and keep the
   original stamps). Its defaults are unchanged, so the IROS demo builds the same bags.
4. First SLAM run: 0 loop closures. The log said `Robot 0 subscribes to velodyne_points world and
   velodyne`: segmapper adds the `na<i>/` prefix only when `number_of_robots > 1`. Fixed by
   setting `/na0/velodyne_points`, `na0/world`, `na0/velodyne` in the launch file. With one robot
   the trajectory topic is also unprefixed, so the script renames it for `eval_multirobot.py`.
5. KITTI SLAM, both methods at 1x. Incremental: 144/144 true closures. Batch: 21/21.
6. KITTI localization. The target map was rebuilt. An incremental SLAM run on scans 0-3212
   (0-333 s, 2.5 km) ends with the `export_target_map` service
   (`/tmp/online_matcher/run_*_segments.csv`), which `target_map_to_pcd.py` converts to a PCD. The
   bag of scans 3213-4543 (333-471 s, 1.2 km) is in the same frame. 52% of that part revisits
   mapped roads; the rest is new road.
   - First attempt: map from the default SLAM config (ICP factors + loop closures). The
     localizations were geometrically consistent (6-20 correspondences), but their centroid
     offsets were 7-20 m. The SLAM map drifted from OXTS by up to 58 m (13 m in z) over 2.5 km,
     while the localization run uses the OXTS odometry prior. Correctness could not be judged
     against GT that way.
   - Fix: the map run uses `odometry_only:=true` (no ICP factors, loop-closure noise 1000 m /
     100 rad). The map stays within 0.4 m of OXTS. SegMatch still segments, describes and
     transfers segments exactly as in SLAM mode: 2077 target segments, 3.8 M points.
   - `eval_localizations.py` compares each localization's mean centroid offset with the offset
     expected from the map-building error at the robot's GT position (tolerance 3 m).
     `record_localizations.py` records the `/segmatch/segment_matches` LINE_LIST, which the worker
     republishes while idle; consecutive duplicates are removed.
7. Localization, both methods at 1x: incremental 507 localizations, batch 198, all true.
8. Extra run, batch SLAM at 0.4x playback (`PLAY_RATE=0.4`, outputs in `ral2018_rate04`): checks
   whether batch's low closure count is only due to its lower rate. See Result.
9. Regression check of the shared image: the default IROS 2017 command (3 robots). See Result.

## Result

`docker run --rm --cpus=6 ... osrr/ethz-asl__segmatch:demo /segmap_docker/run_ral2018.sh`
(localization part from the second, odometry-only map run; SLAM part from the first run):

```
[ral2018] ==== KITTI SLAM (seq. 05): per-step runtimes in ms, mean (SD); paper Table II in brackets ====
[ral2018] module        incremental                       batch                             speedup (paper)
[ral2018] voxel             2.6 (  2.3) [4.1 (1.9)]           2.8 (  0.8) [69.6 (35.1)]     x1.1 (x16.9)
[ral2018] kd-tree          19.6 ( 13.5)                      17.7 (  4.7)                   x0.9
[ral2018] segmentation      8.9 (  7.6) [44.5 (15.2)]       173.5 ( 52.7) [395.1 (123.0)]   x19.4 (x8.9)
[ral2018] recognition       1.7 (  2.3) [3.5 (4.2)]          19.5 ( 24.5) [41.3 (54.5)]     x11.6 (x11.8)
[ral2018] others           11.9 (  6.4) [23.9 (12.7)]        14.8 (  7.7) [34.4 (19.7)]     x1.2 (x1.4)
[ral2018] total            44.7 ( 21.3) [76.0 (33.9)]       228.3 ( 68.0) [540.4 (232.3)]   x5.1 (x7.1)
[ral2018] incremental: 1957 SegMatch steps in 288 s of data -> 6.8 Hz (sensor 10 Hz); mean total 44.7 ms -> max rate 22.4 Hz
[ral2018] incremental: loop closures: 144 found (144 with pose), 144 true, 0 false (tol 3.0 m / 10 deg)
[ral2018] batch: 1065 SegMatch steps in 288 s of data -> 3.7 Hz (sensor 10 Hz); mean total 228.3 ms -> max rate 4.4 Hz
[ral2018] batch: loop closures: 21 found (21 with pose), 21 true, 0 false (tol 3.0 m / 10 deg)
[ral2018] KITTI SLAM (seq. 05): total speedup incremental vs batch x5.1 (paper x7.1)
[ral2018] ==== KITTI localization (seq. 00): per-step runtimes in ms, mean (SD); paper Table II in brackets ====
[ral2018] module        incremental                       batch                             speedup (paper)
[ral2018] voxel             2.3 (  0.6) [4.2 (2.8)]           2.6 (  0.8) [56.9 (19.2)]     x1.1 (x13.5)
[ral2018] kd-tree          18.4 (  5.4)                      17.0 (  5.5)                   x0.9
[ral2018] segmentation      7.7 (  1.5) [40.7 (13.4)]       179.0 ( 61.3) [389.7 (147.8)]   x23.4 (x9.6)
[ral2018] recognition       2.8 (  1.6) [6.0 (3.2)]          38.3 ( 27.3) [85.4 (39.7)]     x13.7 (x14.2)
[ral2018] others            4.9 (  1.5) [10.2 (3.5)]          4.5 (  1.4) [10.0 (3.6)]      x0.9 (x1.0)
[ral2018] total            36.0 (  9.1) [61.2 (23.0)]       241.4 ( 84.1) [542.1 (210.3)]   x6.7 (x8.9)
[ral2018] incremental: 1331 SegMatch steps in 138 s of data -> 9.7 Hz (sensor 10 Hz); mean total 36.0 ms -> max rate 27.8 Hz
[ral2018] incremental: correspondences per published localization 11.0 (min 6)
[ral2018] incremental: localizations: 507 unique, 507 true, 0 false (|offset - expected| <= 3.0 m); residual of true: mean 0.57 m, max 0.83 m
[ral2018] incremental: distance travelled between successive localizations: mean 1.71 m, max 364.6 m, <= 1.5 m in 99% of 517 gaps
[ral2018] batch: 563 SegMatch steps in 138 s of data -> 4.1 Hz (sensor 10 Hz); mean total 241.4 ms -> max rate 4.1 Hz
[ral2018] batch: correspondences per published localization 10.0 (min 6)
[ral2018] batch: localizations: 198 unique, 198 true, 0 false (|offset - expected| <= 3.0 m); residual of true: mean 0.57 m, max 0.80 m
[ral2018] batch: distance travelled between successive localizations: mean 4.64 m, max 386.8 m, <= 1.5 m in 19% of 199 gaps
[ral2018] KITTI localization (seq. 00): total speedup incremental vs batch x6.7 (paper x8.9)
[ral2018] RESULT: DONE
```

The rows of the table:
- voxel = `SM.UpdateLocalMap` without its kd-tree rebuild.
- kd-tree = the local-map kd-tree, rebuilt every step and used by both segmenters. The paper has
  no such row; I include it in the total for both methods.
- others = describe + kNN matching + filtering + target-map transfer.
- Publishing and loop-closure handling are excluded, as in the paper. In SLAM mode they make a
  full `SM` iteration 126 ms, so the incremental pipeline ran at 6.8 Hz there, against 9.7 Hz in
  localization.

Comparison with the paper:

| | paper incremental | paper batch | paper speedup | here incremental | here batch | here speedup |
|---|---|---|---|---|---|---|
| Loc. segmentation (ms) | 40.7 | 389.7 | x9.6 | 7.7 | 179.0 | x23.4 |
| Loc. recognition (ms) | 6.0 | 85.4 | x14.2 | 2.8 | 38.3 | x13.7 |
| Loc. total (ms) | 61.2 | 542.1 | x8.9 | 36.0 | 241.4 | x6.7 |
| SLAM segmentation (ms) | 44.5 | 395.1 | x8.9 | 8.9 | 173.5 | x19.4 |
| SLAM recognition (ms) | 3.5 | 41.3 | x11.8 | 1.7 | 19.5 | x11.6 |
| SLAM total (ms) | 76.0 | 540.4 | x7.1 | 44.7 | 228.3 | x5.1 |
| Loc. gaps <= 1.5 m | > 90% | < 10% | | 99% | 19% | |

The total speedup without the voxel row:
- paper: localization (61.2 - 4.2) vs (542.1 - 56.9) = x8.5; SLAM x6.6
- here (kd-tree excluded too, the paper does not list it): localization 15.3 vs 221.8 ms = x14.5;
  SLAM 22.5 vs 207.8 = x9.2
- with the kd-tree: x6.7 and x5.1

So the claimed order of speedup holds. The total is lower than the paper's only because the
batch voxel filter is gone from this version of the code. Segmentation gains more here than in
the paper, recognition about the same.

The two pipelines give the same localization quality. Against the same target map, every
localization of both pipelines is correct (residual 0.57 m), with about 10 correspondences each.
The incremental pipeline localizes 2.6x more often because it keeps up with the sensor.

The SLAM loop-closure counts (144 against 21) are not a fair quality comparison. The batch
`SimpleEuclideanDistance` path of HEAD gives fresh segment IDs at every step and has no target-map
segment association; the paper's baseline spent 10 ms on that association. Its target map fills
with duplicates: 1320-1595 segments on average against 725 for incremental. In an extra batch run
at 0.4x playback (2345 steps, 8.2 steps per second of data; per-step times unchanged: total
236.9 ms, segmentation 178.6, recognition 20.7) it found **0** loop closures, and without them the
trajectory ATE was 15.3 m. So more steps do not help the batch SLAM path in this code. Its
closures depend on timing, and that cannot be credited to the incremental method alone.

Shared image regression check: the default IROS 2017 command (3 robots on KITTI 05) still passes
after the changes: 102 inter-robot loop closures, 102 true / 0 false, all 3 robots merged, joint
ATE 4.35 m (unmerged 165.4 m), `[demo] RESULT: PASS`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ethz-asl__segmatch.git
cd ethz-asl__segmatch
docker build --progress=plain -t osrr/ethz-asl__segmatch:demo .
# <data>: >= 35 GB free, writable by uid 1000. The first run downloads KITTI raw drives 0018
# (5.5 GB) and 0027 (8.8 GB) by HTTP range requests, writes single-robot bags (~14 GB) and builds
# the seq. 00 target map (one extra 6-min SegMatch run). Later runs reuse them.
docker run --rm --cpus=6 --name osrr_segmatch_ral -e ROS_DOMAIN_ID=1 -v <data>:/data \
    osrr/ethz-asl__segmatch:demo /segmap_docker/run_ral2018.sh
# one experiment / other methods / slower playback for the batch pipeline
docker run --rm --cpus=6 -e EXPERIMENT=slam -v <data>:/data osrr/ethz-asl__segmatch:demo /segmap_docker/run_ral2018.sh
docker run --rm --cpus=6 -e EXPERIMENT=localization -e METHODS="incremental partitioned batch" -v <data>:/data osrr/ethz-asl__segmatch:demo /segmap_docker/run_ral2018.sh
docker run --rm --cpus=6 -e EXPERIMENT=slam -e METHODS=batch -e PLAY_RATE=0.4 -e OUTROOT=/data/ral2018_rate04 -v <data>:/data osrr/ethz-asl__segmatch:demo /segmap_docker/run_ral2018.sh
# the IROS 2017 multi-robot demo is still the default command
docker run --rm --cpus=6 --name osrr_segmatch -e ROS_DOMAIN_ID=1 -v <data>:/data osrr/ethz-asl__segmatch:demo
```

Outputs: `<data>/ral2018/{slam,loc}_<method>/` (`segmapper.log`, `bench/<date>/` per-step
Benchmarker files, `trajectories.csv`, `localizations.csv`, `eval.txt`) and
`<data>/ral2018/map_build/`.

## Limitations / notes

- The batch baseline has no batch voxel filter. HEAD always uses the incremental DVG, and the
  original `pcl::VoxelGrid` + segment-association code of the 2016 SegMatch is gone. So "batch"
  here means batch segmentation and batch geometric verification on the same DVG local map.
- Timings depend on the CPU (i7-11800H laptop, `--cpus=6`; the paper used an i7-6700K,
  single-threaded). The absolute times are about half the paper's for both methods; compare the
  ratios. One run per configuration. Real-time playback means that the batch pipeline processes
  fewer steps, each with more new points, as it would online.
- The target map of seq. 00 was rebuilt: 2077 segments from the first 333 s, built on OXTS
  odometry. The paper's map has 1204 segments, and how it was made is unknown. The localization
  part (333-471 s) is the start offset of the upstream launch file. Only about half of it revisits
  mapped roads, so the maximum gap (365 m) is the unmapped stretch, the same for both methods.
- Localization correctness is judged from the published correspondence markers, against the
  OXTS ground truth (3 m tolerance). Loop closures use the relative-pose logging patch of the IROS
  replication.
- The powerplant experiment (TRADR data, smoothness-constraint segmentation, incremental normals)
  and the 5-robot KITTI 00 run of Section IV-C were not run. The multi-robot path is covered by
  the IROS 2017 replication (3 robots on KITTI 05).
- No training: the paper uses eigenvalue features and kNN matching. The CNN descriptors
  (segmappy) belong to the later SegMap papers.
- No upstream-tracked file was modified.

## Review note (2026-12-16)

Kept as success. The paper's claim is that the incremental pipeline matches the batch pipeline's
localization quality at a fraction of the per-step cost; both parts reproduce on KITTI 00
(100 % correct localizations for both, x6.7 total speedup vs the paper's x8.9, x14.5 once the
voxel-grid rows that the current code no longer distinguishes are excluded). The lower total
ratio is explained by the batch `pcl::VoxelGrid` baseline being gone from HEAD, and the SLAM
loop-closure counts are not used as a quality comparison (see the text). The fork branch
`osrr-replication` is shared with IROS 2017 (same repository); its default demo is still the
IROS 2017 one and was re-checked (PASS).

## Reviewer note (2026-12-16)
Downgraded from success to partial. The paper's numbers were compared: localization speed-up x6.7 vs the paper's x8.9, and SLAM x5.1 vs x7.1, with all localizations correct. But the "batch" baseline is a stand-in: the 2016 batch voxel-grid and segment-association code is no longer in the repo, so both methods use the incremental DVG. The seq. 00 target map was rebuilt, because the original is unavailable. The powerplant experiment and the 5-robot KITTI 00 run were not run.
