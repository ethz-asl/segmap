#!/usr/bin/env python
"""Build a multi-robot bag from KITTI raw 2011_09_30_drive_0018 (= KITTI odometry sequence 05).

The sequence is cut into N contiguous parts of equal length; part i becomes robot i. All parts are
re-stamped to start at the same time, so the N robots are played back simultaneously (as in the
SegMap multi-robot KITTI experiments). Each robot's odometry frame starts at its own first pose,
so the robots do not know where the others are: their maps can only be merged through SegMatch
inter-robot loop closures.

Reads the Velodyne scans and OXTS poses directly from 2011_09_30_drive_0018_sync.zip (may be the
sparse file written by fetch_kitti_drive18.sh) and the calibration from 2011_09_30_calib.zip.
Writes:
  * OUT_BAG: for each robot i, /na<i>/velodyne_points (frame na<i>/velodyne, x y z intensity) and
    /tf na<i>/world -> na<i>/velodyne (the OXTS GPS/INS pose relative to the robot's first pose).
  * OUT_GT: robot,stamp_ns (re-stamped),orig_stamp_ns,x,y,z,r00..r22: velodyne pose in the common
    ground-truth frame (first pose of the whole sequence).

usage: kitti_multirobot_bag.py SYNC_ZIP CALIB_ZIP OUT_BAG OUT_GT --robots N
       [--drive 2011_10_03_drive_0027] [--first-scan I] [--last-scan J] [--keep-frame]
The extra options (used by run_ral2018.sh, RA-L 2018 experiments) select another KITTI raw drive
and a range of scans [I, J); --keep-frame keeps every robot in the ground-truth frame of the whole
drive (first pose of the drive) instead of its own first pose and keeps the original stamps, so
that a single-robot bag cut from the middle of a drive is in the same frame as a target map built
from the start of that drive.
"""
import argparse
import datetime
import math
import zipfile

import numpy as np
import rospy
import rosbag
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage

DRIVE = '2011_09_30/2011_09_30_drive_0018_sync/'  # overridden by --drive
EARTH_RADIUS_M = 6378137.0


def parse_stamp(line):
    date, time = line.strip().split(' ')
    hms, frac = time.split('.')
    dt = datetime.datetime.strptime(date + ' ' + hms, '%Y-%m-%d %H:%M:%S')
    epoch = (dt - datetime.datetime(1970, 1, 1)).total_seconds()
    return int(epoch) * 1000000000 + int((frac + '000000000')[:9])


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz.dot(ry).dot(rx)


def quat(r):
    """Rotation matrix -> (x, y, z, w)."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    q[3] = (r[k, j] - r[j, k]) / s
    return tuple(q)


def load_calib(calib_zip):
    calib = {}
    for line in zipfile.ZipFile(calib_zip).read(DRIVE.split('/')[0] + '/calib_imu_to_velo.txt').decode().splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            calib[k] = v
    t_velo_imu = np.eye(4)
    t_velo_imu[:3, :3] = np.array([float(x) for x in calib['R'].split()]).reshape(3, 3)
    t_velo_imu[:3, 3] = [float(x) for x in calib['T'].split()]
    return np.linalg.inv(t_velo_imu)


def gt_poses(z, n, t_imu_velo):
    """Velodyne poses (4x4) in the frame of the first pose, from the OXTS GPS/INS (KITTI devkit)."""
    scale = None
    t0_inv = None
    poses = []
    for i in range(n):
        o = [float(x) for x in z.read(DRIVE + 'oxts/data/%010d.txt' % i).decode().split()]
        lat, lon, alt, roll, pitch, yaw = o[:6]
        if scale is None:
            scale = math.cos(lat * math.pi / 180.0)
        t = np.eye(4)
        t[:3, :3] = rot(roll, pitch, yaw)
        t[:3, 3] = [scale * lon * math.pi * EARTH_RADIUS_M / 180.0,
                    scale * EARTH_RADIUS_M * math.log(math.tan((90.0 + lat) * math.pi / 360.0)), alt]
        if t0_inv is None:
            t0_inv = np.linalg.inv(t)
        poses.append(t0_inv.dot(t).dot(t_imu_velo))
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sync_zip')
    ap.add_argument('calib_zip')
    ap.add_argument('out_bag')
    ap.add_argument('out_gt')
    ap.add_argument('--robots', type=int, default=3)
    ap.add_argument('--drive', default='2011_09_30_drive_0018')
    ap.add_argument('--first-scan', type=int, default=0)
    ap.add_argument('--last-scan', type=int, default=-1)
    ap.add_argument('--keep-frame', action='store_true')
    a = ap.parse_args()
    global DRIVE
    DRIVE = a.drive[:10] + '/' + a.drive + '_sync/'

    z = zipfile.ZipFile(a.sync_zip)
    stamps = [parse_stamp(l) for l in z.read(DRIVE + 'velodyne_points/timestamps.txt').decode().splitlines() if l.strip()]
    n = len(stamps)
    poses = gt_poses(z, n, load_calib(a.calib_zip))
    lo = a.first_scan
    hi = n if a.last_scan < 0 else min(a.last_scan, n)
    bounds = [lo + int(round(k * (hi - lo) / float(a.robots))) for k in range(a.robots + 1)]
    fields = [PointField('x', 0, PointField.FLOAT32, 1), PointField('y', 4, PointField.FLOAT32, 1),
              PointField('z', 8, PointField.FLOAT32, 1), PointField('intensity', 12, PointField.FLOAT32, 1)]
    bag = rosbag.Bag(a.out_bag, 'w')
    gt = open(a.out_gt, 'w')
    gt.write('robot,stamp_ns,orig_stamp_ns,x,y,z,r00,r01,r02,r10,r11,r12,r20,r21,r22\n')
    for r in range(a.robots):
        first, last = bounds[r], bounds[r + 1]
        start_inv = np.eye(4) if a.keep_frame else np.linalg.inv(poses[first])
        prefix = 'na%d' % r
        path_m = sum(np.linalg.norm(poses[i + 1][:3, 3] - poses[i][:3, 3]) for i in range(first, last - 1))
        print('[bag] robot %d: scans %d-%d, t = %.1f-%.1f s of the sequence, %.0f m'
              % (r, first, last - 1, (stamps[first] - stamps[0]) * 1e-9, (stamps[last - 1] - stamps[0]) * 1e-9, path_m))
        for i in range(first, last):
            new_ns = stamps[i] if a.keep_frame else stamps[0] + (stamps[i] - stamps[first])
            stamp = rospy.Time(new_ns // 1000000000, new_ns % 1000000000)
            g = poses[i]
            gt.write('%d,%d,%d,%.4f,%.4f,%.4f,' % (r, new_ns, stamps[i], g[0, 3], g[1, 3], g[2, 3])
                     + ','.join('%.7f' % v for v in g[:3, :3].ravel()) + '\n')
            odom = start_inv.dot(g)
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = prefix + '/world'
            tf.child_frame_id = prefix + '/velodyne'
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = odom[:3, 3]
            q = quat(odom[:3, :3])
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = q
            bag.write('/tf', TFMessage([tf]), stamp)

            raw = z.read(DRIVE + 'velodyne_points/data/%010d.bin' % i)
            msg = PointCloud2()
            msg.header.stamp = stamp
            msg.header.frame_id = prefix + '/velodyne'
            msg.height = 1
            msg.width = len(raw) // 16
            msg.fields = fields
            msg.is_bigendian = False
            msg.point_step = 16
            msg.row_step = len(raw)
            msg.data = raw
            msg.is_dense = True
            bag.write('/' + prefix + '/velodyne_points', msg, stamp)
    bag.close()
    gt.close()
    print('[bag] wrote %d scans for %d robots to %s' % (hi - lo, a.robots, a.out_bag))


if __name__ == '__main__':
    main()
