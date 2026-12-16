#!/usr/bin/env python
"""Evaluate a multi-robot segmapper run against the OXTS ground truth.

1. Loop closures. Each SegMatch loop closure (intra-robot: same track, inter-robot: two tracks)
   constrains the poses of robot a at time_a and robot b at time_b with the relative pose a_T_a_b
   printed by the logging patch applied in the Dockerfile. It is TRUE if it agrees with the
   ground-truth relative pose within TRANS_TOL_M and ROT_TOL_DEG.
2. Map merging. Robots linked by true inter-robot loop closures form groups; the claim is met when
   all robots end up in one group (one common map).
3. Map / trajectory error. The final trajectories of all robots (in the common segmapper "map"
   frame) are aligned to the ground truth with ONE rigid transform and the absolute trajectory
   error (ATE) of all poses is reported. For reference, the same is computed for the input
   odometry of each robot placed at the origin (what the robots' maps are without merging), and
   per robot (each robot aligned on its own).

usage: eval_multirobot.py segmapper.log gt.csv trajectories.csv n_robots
env: TRANS_TOL_M (3), ROT_TOL_DEG (10), PASS_MAX_ATE_M (5.0)
PASS = no false loop closure, all robots linked into one map, joint ATE RMSE <= PASS_MAX_ATE_M.
"""
import bisect
import math
import os
import re
import sys

import numpy as np

log, gt_csv, traj_csv, n_robots = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
trans_tol = float(os.environ.get('TRANS_TOL_M', 3))
rot_tol = float(os.environ.get('ROT_TOL_DEG', 10))
max_ate = float(os.environ.get('PASS_MAX_ATE_M', 5.0))

# ground truth per robot: re-stamped time -> velodyne pose in the common GT frame
gt = dict((r, ([], [])) for r in range(n_robots))
for line in open(gt_csv).readlines()[1:]:
    v = line.strip().split(',')
    t = np.eye(4)
    t[:3, 3] = [float(x) for x in v[3:6]]
    t[:3, :3] = np.array([float(x) for x in v[6:15]]).reshape(3, 3)
    gt[int(v[0])][0].append(int(v[1]))
    gt[int(v[0])][1].append(t)


def gt_at(robot, stamp_ns):
    st, poses = gt[robot]
    i = bisect.bisect_left(st, stamp_ns)
    i = min(max(i, 0), len(st) - 1)
    if i > 0 and abs(st[i - 1] - stamp_ns) < abs(st[i] - stamp_ns):
        i -= 1
    return poses[i]


def quat_to_rot(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_err_deg(r):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2))))


# final estimated trajectories: topic .../na<i>/trajectory
est = dict((r, []) for r in range(n_robots))
for line in open(traj_csv).readlines()[1:]:
    v = line.strip().split(',')
    m = re.search(r'na(\d+)/trajectory', v[0])
    if not m:
        continue
    t = np.eye(4)
    t[:3, 3] = [float(x) for x in v[2:5]]
    t[:3, :3] = quat_to_rot(*[float(x) for x in v[5:9]])
    est[int(m.group(1))].append((int(v[1]), t))
# laser_slam times are relative to each worker's first scan (= first pose of its trajectory)
base = dict((r, min(s for s, _ in est[r]) if est[r] else gt[r][0][0]) for r in range(n_robots))

text = open(log).read()
n_found = len(re.findall(r'Found loop closure!', text))
pat = (r'\[replication\] loop closure track_a: (\d+) track_b: (\d+) time_a_ns: (\d+) '
       r'time_b_ns: (\d+) a_T_a_b: ([-0-9.e+ ]+)')
rows = []
for ra, rb, ta, tb, m in re.findall(pat, text):
    ra, rb = int(ra), int(rb)
    e = np.array([float(x) for x in m.split()[:16]]).reshape(4, 4)
    ga, gb = gt_at(ra, base[ra] + int(ta)), gt_at(rb, base[rb] + int(tb))
    gt_rel = np.linalg.inv(ga).dot(gb)
    err = np.linalg.inv(gt_rel).dot(e)
    et, er = np.linalg.norm(err[:3, 3]), rot_err_deg(err[:3, :3])
    rows.append((ra, rb, int(ta) * 1e-9, int(tb) * 1e-9, np.linalg.norm(gt_rel[:3, 3]), et, er,
                 et <= trans_tol and er <= rot_tol))

print('[demo] %-4s %5s %5s %8s %8s %11s %9s %10s  %s' % ('#', 'rob_a', 'rob_b', 't_a[s]', 't_b[s]', 'GT|a-b|[m]',
                                                          'err_t[m]', 'err_r[deg]', 'verdict'))
for k, r in enumerate(rows):
    print('[demo] %-4d %5d %5d %8.1f %8.1f %11.2f %9.2f %10.2f  %s' % ((k + 1,) + r[:7] + ('TRUE' if r[7] else 'FALSE',)))

# robot groups linked by true inter-robot closures (union-find)
parent = list(range(n_robots))


def find(i):
    while parent[i] != i:
        i = parent[i]
    return i


pairs = {}
for r in rows:
    if r[0] != r[1]:
        key = tuple(sorted((r[0], r[1])))
        pairs.setdefault(key, [0, 0])[0 if r[7] else 1] += 1
        if r[7]:
            parent[find(r[0])] = find(r[1])
groups = {}
for i in range(n_robots):
    groups.setdefault(find(i), []).append(i)
for key in sorted(pairs):
    print('[demo] inter-robot pair %d-%d: %d true, %d false closures' % (key + tuple(pairs[key])))


def align(p_est, p_gt):
    """Rigid (no scale) least-squares alignment of p_est to p_gt (Umeyama/Kabsch); returns errors."""
    me, mg = p_est.mean(0), p_gt.mean(0)
    u, _, vt = np.linalg.svd((p_gt - mg).T.dot(p_est - me))
    d = np.diag([1, 1, np.sign(np.linalg.det(u.dot(vt)))])
    r = u.dot(d).dot(vt)
    return np.linalg.norm(p_gt - (r.dot((p_est - me).T).T + mg), axis=1)


def stats(e):
    return 'RMSE %.2f m, mean %.2f m, max %.2f m (%d poses)' % (math.sqrt((e ** 2).mean()), e.mean(), e.max(), len(e))


all_e, all_g, all_o = [], [], []
per_robot = []
for r in range(n_robots):
    if not est[r]:
        print('[demo] robot %d: no trajectory received' % r)
        continue
    pe = np.array([t[:3, 3] for _, t in est[r]])
    pg = np.array([gt_at(r, s)[:3, 3] for s, _ in est[r]])
    g0 = np.linalg.inv(gt_at(r, base[r]))
    po = np.array([g0.dot(gt_at(r, s))[:3, 3] for s, _ in est[r]])  # input odometry, robot at origin
    all_e.append(pe)
    all_g.append(pg)
    all_o.append(po)
    per_robot.append(align(pe, pg))
    print('[demo] robot %d: %d poses, %.0f s; own-frame ATE %s' % (r, len(pe), (est[r][-1][0] - base[r]) * 1e-9,
                                                                  stats(per_robot[-1])))
ate = align(np.vstack(all_e), np.vstack(all_g)) if all_e else np.array([float('inf')])
ate_unmerged = align(np.vstack(all_o), np.vstack(all_g)) if all_o else np.array([float('inf')])
print('[demo] joint ATE, all robots in the merged map, one rigid alignment: ' + stats(ate))
print('[demo] joint ATE of the unmerged maps (each robot at the origin of its own odometry frame): ' + stats(ate_unmerged))

print('[demo] ---- Benchmarker statistics: mean (sd), times in ms ----')
for l in text.splitlines():
    m = re.match(r'^\s*(Times\.SM[A-Za-z.]*|Values\.SM\.(NumValidSegments|TargetMapSegments)):\s', l)
    if m and m.group(1).count('.') <= 3:
        print('[demo] ' + l.strip())

n_true = sum(1 for r in rows if r[7])
n_inter = sum(1 for r in rows if r[0] != r[1])
n_inter_true = sum(1 for r in rows if r[0] != r[1] and r[7])
print('[demo] loop closures: %d found (%d with pose), %d true, %d false (tol %.1f m / %.0f deg); '
      'inter-robot %d (%d true), intra-robot %d (%d true)'
      % (n_found, len(rows), n_true, len(rows) - n_true, trans_tol, rot_tol, n_inter, n_inter_true,
         len(rows) - n_inter, n_true - n_inter_true))
print('[demo] robot groups after merging: %s' % ' '.join('{%s}' % ','.join(str(i) for i in g) for g in groups.values()))
ok = (len(rows) - n_true == 0 and len(groups) == 1 and len(rows) == n_found and len(all_e) == n_robots
      and math.sqrt((ate ** 2).mean()) <= max_ate)
print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
