#!/usr/bin/env python
"""Compare the incremental and batch SegMatch pipelines of run_ral2018.sh with Table II of the
RA-L 2018 paper (per-step runtimes in ms, mean +- SD) and summarize the localization / loop-closure
quality of every run.

Modules (laser_slam Benchmarker topics, per SegMatch step):
  voxel filtering = Times.SM.UpdateLocalMap minus its kd-tree rebuild (pose update + insertion
                    of the queued scans in the dynamic voxel grid; the batch pcl::VoxelGrid of the
                    paper's baseline no longer exists in this code, both methods use the DVG)
  kd-tree         = Times.SM.UpdateLocalMap.UpdatePointsNeighborsProvider (kd-tree of the local
                    map, rebuilt every step and used by both segmenters; not a row of Table II)
  segmentation    = Times.SM.Worker.Segmenter
  recognition     = Times.SM.Worker.Recognition
  others          = Describe + FindMatches + FilterMatches + transferSourceToTarget
  total           = sum of the four (loop-closure handling and publishing excluded, as in the paper)

usage: ral2018_compare.py OUTROOT METHOD [METHOD ...]
"""
import glob
import math
import os
import sys

PAPER = {  # Table II, ms (mean, sd)
    'slam': {'incremental': {'voxel': (4.11, 1.88), 'segmentation': (44.5, 15.2), 'recognition': (3.5, 4.15),
                             'others': (23.9, 12.7), 'total': (76.0, 33.9)},
             'batch': {'voxel': (69.6, 35.1), 'segmentation': (395.1, 123.0), 'recognition': (41.3, 54.5),
                       'others': (34.4, 19.7), 'total': (540.4, 232.3)}},
    'loc': {'incremental': {'voxel': (4.2, 2.8), 'segmentation': (40.7, 13.4), 'recognition': (6.0, 3.2),
                            'others': (10.2, 3.5), 'total': (61.2, 23.0)},
            'batch': {'voxel': (56.9, 19.2), 'segmentation': (389.7, 147.8), 'recognition': (85.4, 39.7),
                      'others': (10.0, 3.6), 'total': (542.1, 210.3)}},
}
MODULES = [('voxel', ['SM/UpdateLocalMap', '-SM/UpdateLocalMap/UpdatePointsNeighborsProvider']),
           ('kd-tree', ['SM/UpdateLocalMap/UpdatePointsNeighborsProvider']),
           ('segmentation', ['SM/Worker/Segmenter']),
           ('recognition', ['SM/Worker/Recognition']),
           ('others', ['SM/Worker/Describe', 'SM/Worker/FindMatches', 'SM/Worker/FilterMatches',
                       'SM/Worker/transferSourceToTarget'])]


def read_topic(bench, topic):
    """step_id -> summed value (ms) of one Benchmarker topic file."""
    out = {}
    path = os.path.join(bench, 'Times', topic + '.txt')
    if not os.path.exists(path):
        return out
    for line in open(path):
        v = line.split()
        if len(v) == 3:
            out[int(v[0])] = out.get(int(v[0]), 0.0) + float(v[2])
    return out


def read_values(bench, topic):
    path = os.path.join(bench, 'Values', topic + '.txt')
    if not os.path.exists(path):
        return []
    return [float(l.split()[2]) for l in open(path) if len(l.split()) == 3]


def stats(xs):
    if not xs:
        return float('nan'), float('nan')
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def timings(run):
    benches = sorted(glob.glob(os.path.join(run, 'bench', '*')))
    if not benches:
        return None
    bench = benches[-1]
    steps = sorted(read_topic(bench, 'SM/Worker/Segmenter'))
    per = {}
    for name, topics in MODULES:
        data = [(-1.0 if t.startswith('-') else 1.0, read_topic(bench, t.lstrip('-'))) for t in topics]
        per[name] = [sum(sign * d.get(s, 0.0) for sign, d in data) for s in steps]
    per['total'] = [sum(per[n][i] for n, _ in MODULES) for i in range(len(steps))]
    res = dict((k, stats(v)) for k, v in per.items())
    res['steps'] = len(steps)
    res['bench'] = bench
    return res


def play_seconds(run):
    """Duration of the bag playback from the 'bag finished after N s wall' line is not in the run
    dir; use the trajectory span instead (sim time of first/last pose)."""
    path = os.path.join(run, 'trajectories.csv')
    if not os.path.exists(path):
        return float('nan')
    st = [int(l.split(',')[1]) for l in open(path).readlines()[1:]]
    return (max(st) - min(st)) * 1e-9 if st else float('nan')


def main():
    root, methods = sys.argv[1], sys.argv[2:]
    ok = True
    for exp, label in (('slam', 'KITTI SLAM (seq. 05)'), ('loc', 'KITTI localization (seq. 00)')):
        runs = dict((m, os.path.join(root, '%s_%s' % (exp, m))) for m in methods)
        runs = dict((m, r) for m, r in runs.items() if os.path.isdir(r))
        if not runs:
            continue
        t = dict((m, timings(r)) for m, r in runs.items())
        print('[ral2018] ==== %s: per-step runtimes in ms, mean (SD); paper Table II in brackets ====' % label)
        print('[ral2018] %-14s' % 'module' + ''.join('%-34s' % m for m in runs) + ('speedup (paper)' if 'batch' in t and 'incremental' in t else ''))
        for name in ['voxel', 'kd-tree', 'segmentation', 'recognition', 'others', 'total']:
            line = '[ral2018] %-14s' % name
            for m in runs:
                if t[m] is None:
                    line += '%-34s' % 'no benchmark data'
                    continue
                mean, sd = t[m][name]
                p = PAPER[exp].get(m, {}).get(name)
                line += '%-34s' % ('%7.1f (%5.1f)' % (mean, sd) + (' [%.1f (%.1f)]' % p if p else ''))
            if t.get('batch') and t.get('incremental'):
                sp = t['batch'][name][0] / max(t['incremental'][name][0], 1e-9)
                line += 'x%.1f' % sp
                if name in PAPER[exp]['batch']:
                    line += ' (x%.1f)' % (PAPER[exp]['batch'][name][0] / PAPER[exp]['incremental'][name][0])
            print(line)
        for m, r in runs.items():
            if t[m] is None:
                ok = False
                continue
            dur = play_seconds(r)
            print('[ral2018] %s: %d SegMatch steps in %.0f s of data -> %.1f Hz (sensor 10 Hz); mean total %.1f ms -> max rate %.1f Hz'
                  % (m, t[m]['steps'], dur, t[m]['steps'] / dur if dur == dur and dur > 0 else float('nan'),
                     t[m]['total'][0], 1000.0 / t[m]['total'][0] if t[m]['total'][0] > 0 else float('nan')))
            if exp == 'slam':
                ev = os.path.join(r, 'eval.txt')
                if os.path.exists(ev):
                    for line in open(ev):
                        if 'loop closures:' in line or 'own-frame ATE' in line:
                            print('[ral2018] %s: %s' % (m, line.strip().replace('[demo] ', '')))
            else:
                loc = os.path.join(r, 'localizations.csv')
                rows = [l.strip().split(',') for l in open(loc).readlines()[1:]] if os.path.exists(loc) else []
                ncorr = [int(x[1]) for x in rows]
                print('[ral2018] %s: correspondences per published localization %.1f (min %s)'
                      % (m, stats(ncorr)[0], min(ncorr) if ncorr else '-'))
                ev = os.path.join(r, 'eval.txt')
                if os.path.exists(ev):
                    for line in open(ev):
                        if line.startswith('localizations:'):
                            print('[ral2018] %s: %s' % (m, line.strip()))
                dists = read_values(t[m]['bench'], 'SM/LocalizationDistances')
                if dists:
                    within = sum(1 for d in dists if d <= 1.5) / float(len(dists))
                    print('[ral2018] %s: distance travelled between successive localizations: mean %.2f m, max %.1f m, <= 1.5 m in %.0f%% of %d gaps'
                          % (m, stats(dists)[0], max(dists), 100 * within, len(dists)))
        if t.get('batch') and t.get('incremental'):
            sp = t['batch']['total'][0] / t['incremental']['total'][0]
            p = PAPER[exp]['batch']['total'][0] / PAPER[exp]['incremental']['total'][0]
            print('[ral2018] %s: total speedup incremental vs batch x%.1f (paper x%.1f)' % (label, sp, p))
    print('[ral2018] RESULT: %s' % ('DONE' if ok else 'INCOMPLETE'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
