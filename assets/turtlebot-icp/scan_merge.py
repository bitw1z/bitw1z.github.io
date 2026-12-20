"""Capture LiDAR scans on demand and merge them in the odometry frame."""

import math
import threading

import numpy as np
import rclpy
import sensor_msgs_py.point_cloud2 as pc2
from laser_geometry import LaserProjection
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener


class PauseAndCapture(Node):
    def __init__(self):
        super().__init__('pause_and_capture')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.laser_projector = LaserProjection()
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data
        )
        self.pc_pub = self.create_publisher(PointCloud2, '/accumulated_cloud', 10)
        self.accumulated_points = []

        self.capture_requested = threading.Event()
        self.latest_scan = None
        self.transform_attempts = 0
        self.delay_timer = self.create_timer(0.1, self.delayed_transform_lookup)
        self.delay_timer.cancel()
        self.input_thread = threading.Thread(target=self.key_press_listener, daemon=True)
        self.input_thread.start()

    def key_press_listener(self):
        """Request one scan each time the operator presses Enter."""
        while True:
            try:
                input('>> Press Enter to capture scan: ')
            except EOFError:
                return
            self.capture_requested.set()

    def scan_callback(self, scan_msg):
        if self.latest_scan is not None or not self.capture_requested.is_set():
            return

        self.capture_requested.clear()
        self.latest_scan = scan_msg
        self.transform_attempts = 0
        self.delay_timer.reset()

    def delayed_transform_lookup(self):
        """Give TF time to receive the pose at the LiDAR scan's timestamp."""
        scan = self.latest_scan
        try:
            transform = self.tf_buffer.lookup_transform(
                'odom', scan.header.frame_id, Time.from_msg(scan.header.stamp)
            )
        except TransformException as error:
            self.transform_attempts += 1
            if self.transform_attempts == 5:
                self.delay_timer.cancel()
                self.latest_scan = None
                self.get_logger().warning(f'Scan skipped because TF was unavailable: {error}')
            return

        self.delay_timer.cancel()
        self.latest_scan = None
        cloud = self.laser_projector.projectLaser(scan)
        points = self.transform_pointcloud2(cloud, transform)
        if points:
            self.merge_scan(points, scan.header.stamp)

    def transform_pointcloud2(self, cloud_msg, transform):
        """Apply the laser-to-odometry rotation and translation to each point."""
        translation = transform.transform.translation
        q = transform.transform.rotation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x**2 + q.y**2))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))

        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        rotation = rz @ ry @ rx

        rows = pc2.read_points(cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True)
        points = np.array([tuple(row) for row in rows], dtype=float).reshape(-1, 3)
        offset = np.array([translation.x, translation.y, translation.z])
        return (points @ rotation.T + offset).tolist()

    def merge_scan(self, points, stamp):
        self.accumulated_points.extend(points)
        self.publish_cloud(self.pc_pub, self.accumulated_points, stamp)

    def publish_cloud(self, publisher, points, stamp):
        header = Header(stamp=stamp, frame_id='odom')
        publisher.publish(pc2.create_cloud_xyz32(header, points))


def run(node_type, args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = node_type()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def main(args=None):
    run(PauseAndCapture, args)


if __name__ == '__main__':
    main()
