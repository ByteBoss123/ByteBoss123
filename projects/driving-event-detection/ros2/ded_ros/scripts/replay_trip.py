#!/usr/bin/env python3
"""Replay a 25 Hz trip CSV (t,ax,ay,gz) as sensor_msgs/Imu on /imu, stamped with
the trip time, like a rosbag replay. Waits for the detector to subscribe first."""
import csv
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Imu


def main():
    path = sys.argv[1]
    rclpy.init()
    node = Node("trip_replay")
    qos = QoSProfile(depth=100000, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    pub = node.create_publisher(Imu, "imu", qos)
    t0 = time.time()
    while pub.get_subscription_count() == 0 and time.time() - t0 < 30:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.get_logger().info(f"subscribers: {pub.get_subscription_count()}")
    time.sleep(0.5)
    n = 0
    with open(path) as f:
        for row in csv.DictReader(f):
            m = Imu()
            t = float(row["t"])
            m.header.stamp.sec = int(t)
            m.header.stamp.nanosec = int(round((t - int(t)) * 1e9))
            m.header.frame_id = "imu_link"
            m.linear_acceleration.x = float(row["ax"])
            m.linear_acceleration.y = float(row["ay"])
            m.angular_velocity.z = float(row["gz"])
            pub.publish(m)
            n += 1
            if n % 200 == 0:
                time.sleep(0.02)          # let the executor drain; ~10k msg/s
    time.sleep(2.0)
    node.get_logger().info(f"replayed {n} IMU messages from {path}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
