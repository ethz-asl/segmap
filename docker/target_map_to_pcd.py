#!/usr/bin/env python
"""Convert a SegMatch target-map export (run_<date>_segments.csv: 'segment_id x y z' per point,
written by the /SegMapper export_target_map service) to the ASCII PCD (x y z) that the
localization mode loads as target_cloud_filename.

usage: target_map_to_pcd.py SEGMENTS_CSV OUT_PCD
"""
import sys


def main():
    src, dst = sys.argv[1], sys.argv[2]
    pts = []
    segs = set()
    with open(src) as f:
        for line in f:
            v = line.split()
            if len(v) < 4:
                continue
            segs.add(v[0])
            pts.append(' '.join(v[1:4]))
    with open(dst, 'w') as f:
        f.write('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\n'
                'TYPE F F F\nCOUNT 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\n'
                'DATA ascii\n' % (len(pts), len(pts)))
        f.write('\n'.join(pts) + '\n')
    print('[map] %d target-map segments, %d points -> %s' % (len(segs), len(pts), dst))


if __name__ == '__main__':
    main()
