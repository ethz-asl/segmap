#!/usr/bin/env python
"""Check every SegMatch localization of the KITTI localization experiment against ground truth.

The localization run's local map is in the OXTS ground-truth frame (odometry prior, bag written
with --keep-frame). The target map was built by an online SLAM run whose estimated trajectory
drifts from the OXTS one, so a target segment seen at ground-truth point X sits at
X_map = T_est_i * inv(T_gt_i) * X, where i is the map-building pose nearest to X. For a correct
localization the mean offset (local-map centroid - target-map centroid) of its correspondences is
therefore X - X_map, evaluated here at the robot's ground-truth position; a localization is TRUE
if the measured offset agrees with this expectation within LOC_TOL_M (3 m).

usage: eval_localizations.py LOCALIZATIONS_CSV LOC_GT_CSV MAP_TRAJ_CSV MAP_GT_CSV
prints one summary line: n, true, false, residual stats (consecutive duplicate markers removed).
"""
import bisect
import os
import sys

import numpy as np


def read_gt(path):
    st, poses = [], []
    for line in open(path).readlines()[1:]:
        v = line.strip().split(',')
        t = np.eye(4)
        t[:3, 3] = [float(x) for x in v[3:6]]
        t[:3, :3] = np.array([float(x) for x in v[6:15]]).reshape(3, 3)
        st.append(int(v[2]))
        poses.append(t)
    return st, poses


def quat_to_rot(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_traj(path):
    st, poses = [], []
    for line in open(path).readlines()[1:]:
        v = line.strip().split(',')
        t = np.eye(4)
        t[:3, 3] = [float(x) for x in v[2:5]]
        t[:3, :3] = quat_to_rot(*[float(x) for x in v[5:9]])
        st.append(int(v[1]))
        poses.append(t)
    return st, poses


def nearest(st, s):
    i = bisect.bisect_left(st, s)
    i = min(max(i, 0), len(st) - 1)
    if i > 0 and abs(st[i - 1] - s) < abs(st[i] - s):
        i -= 1
    return i


def main():
    loc_csv, loc_gt, map_traj, map_gt = sys.argv[1:5]
    tol = float(os.environ.get('LOC_TOL_M', 3.0))
    lst, lposes = read_gt(loc_gt)
    mst, mposes = read_gt(map_gt)
    est_st, est_poses = read_traj(map_traj)
    # map-building pose pairs (estimate, ground truth), by stamp
    pairs = []
    for s, e in zip(est_st, est_poses):
        g = mposes[nearest(mst, s)]
        pairs.append((g, e))
    gpos = np.array([g[:3, 3] for g, _ in pairs])
    rows, prev = [], None
    for line in open(loc_csv).readlines()[1:]:
        v = line.strip().split(',')
        key = tuple(v[1:])
        if key == prev:
            continue
        prev = key
        rows.append((float(v[0]), np.array([float(x) for x in v[2:5]])))
    res = []
    for t, off in rows:
        p = lposes[nearest(lst, int(t * 1e9))][:3, 3]
        i = int(np.argmin(np.linalg.norm(gpos - p, axis=1)))
        g, e = pairs[i]
        x_map = e.dot(np.linalg.inv(g)).dot(np.append(p, 1.0))[:3]
        res.append(float(np.linalg.norm(off - (p - x_map))))
    good = [r for r in res if r <= tol]
    print('localizations: %d unique, %d true, %d false (|offset - expected| <= %.1f m); residual of true: mean %.2f m, max %.2f m'
          % (len(res), len(good), len(res) - len(good), tol,
             sum(good) / len(good) if good else float('nan'), max(good) if good else float('nan')))
    if len(res) > len(good):
        print('false localizations: residuals ' + ' '.join('%.1f' % r for r in res if r > tol)[:400])
    return 0


if __name__ == '__main__':
    sys.exit(main())
