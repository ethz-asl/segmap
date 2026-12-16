#!/usr/bin/env python
"""Record every successful SegMatch localization (RA-L 2018 KITTI localization experiment).

In localization mode the SegMatchWorker publishes, for every successful localization, the
recognized segment correspondences as a LINE_LIST marker on /segmatch/segment_matches: pairs of
(local-map segment centroid, target-map segment centroid lowered by
distance_to_lower_target_cloud_for_viz_m). The local map is expressed in the robot's world frame
(OXTS odometry prior, same frame as the target map built from the start of the drive), so for a
correct localization the matched centroids nearly coincide; for a wrong one they are far apart.
Writes OUT_CSV: sim_time_s,n_correspondences,mean_dx,mean_dy,mean_dz,median_offset_m,max_offset_m

usage: record_localizations.py OUT_CSV
"""
import sys

import numpy as np
import rospy
from visualization_msgs.msg import Marker

rows = []


def callback(msg, z_offset):
    pts = msg.points
    if len(pts) < 2:
        return
    a = np.array([[p.x, p.y, p.z] for p in pts[0::2]])
    b = np.array([[p.x, p.y, p.z + z_offset] for p in pts[1::2]])
    d = a - b
    n = np.linalg.norm(d, axis=1)
    m = d.mean(axis=0)
    rows.append((rospy.get_time(), len(a), m[0], m[1], m[2], float(np.median(n)), float(n.max())))


def main():
    out_csv = sys.argv[1]
    rospy.init_node('localization_recorder')
    z_offset = 25.0
    for _ in range(30):
        if rospy.has_param('/SegMapper/SegMatchWorker/distance_to_lower_target_cloud_for_viz_m'):
            z_offset = float(rospy.get_param('/SegMapper/SegMatchWorker/distance_to_lower_target_cloud_for_viz_m'))
            break
        rospy.sleep(1.0)
    rospy.Subscriber('/segmatch/segment_matches', Marker, callback, callback_args=z_offset, queue_size=100)
    rospy.spin()
    with open(out_csv, 'w') as f:
        f.write('sim_time_s,n_correspondences,mean_dx,mean_dy,mean_dz,median_offset_m,max_offset_m\n')
        for r in rows:
            f.write('%.3f,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n' % r)
    print('[record] wrote %d localizations to %s' % (len(rows), out_csv))


if __name__ == '__main__':
    main()
