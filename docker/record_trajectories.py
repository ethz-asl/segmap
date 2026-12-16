#!/usr/bin/env python
"""Keep the latest nav_msgs/Path published on every '.../trajectory' topic (one per robot) and
write them to a CSV when the node is shut down (topic,stamp_ns,x,y,z,qx,qy,qz,qw).

usage: record_trajectories.py OUT_CSV
"""
import sys
import threading

import rospy
from nav_msgs.msg import Path

latest = {}
lock = threading.Lock()


def callback(msg, topic):
    with lock:
        latest[topic] = msg


def write(out_csv):
    with lock, open(out_csv, 'w') as f:
        f.write('topic,stamp_ns,x,y,z,qx,qy,qz,qw\n')
        for topic in sorted(latest):
            for p in latest[topic].poses:
                o, q = p.pose.position, p.pose.orientation
                f.write('%s,%d,%.4f,%.4f,%.4f,%.7f,%.7f,%.7f,%.7f\n'
                        % (topic, p.header.stamp.to_nsec(), o.x, o.y, o.z, q.x, q.y, q.z, q.w))
    print('[record] wrote %s: %s' % (out_csv, ', '.join('%s %d poses' % (t, len(latest[t].poses)) for t in sorted(latest))))


def main():
    out_csv = sys.argv[1]
    rospy.init_node('trajectory_recorder')
    subscribed = set()
    rate = rospy.Rate(0.5)
    while not rospy.is_shutdown():
        for topic, kind in rospy.get_published_topics():
            if kind == 'nav_msgs/Path' and topic.endswith('/trajectory') and topic not in subscribed:
                rospy.Subscriber(topic, Path, callback, callback_args=topic, queue_size=1)
                subscribed.add(topic)
        try:
            rate.sleep()
        except rospy.ROSInterruptException:
            break
    write(out_csv)


if __name__ == '__main__':
    main()
