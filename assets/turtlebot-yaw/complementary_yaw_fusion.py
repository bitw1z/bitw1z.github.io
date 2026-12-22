"""Fuse yaw estimates from the IMU and wheel odometry."""

import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64


class ComplemantaryYawFusion(Node):
    def __init__(self):
        super().__init__('complemantary_yaw_fusion')
        self.alpha = 0.5
        self.imu_theta = None
        self.odom_theta = None

        self.publisher = self.create_publisher(Float64, '/yaw/fused', 10)
        self.imu_subscription = self.create_subscription(
            Float64, '/yaw/imu', self.imu_callback, 10
        )
        self.odom_subscription = self.create_subscription(
            Float64, '/yaw/odom', self.odom_callback, 10
        )

    def imu_callback(self, msg):
        self.imu_theta = msg.data
        self.publish_fused_yaw()

    def odom_callback(self, msg):
        self.odom_theta = msg.data
        self.publish_fused_yaw()

    def publish_fused_yaw(self):
        if self.imu_theta is None or self.odom_theta is None:
            return

        fused = self.alpha * self.imu_theta + (1.0 - self.alpha) * self.odom_theta
        fused = fused % (2 * math.pi)
        if fused > math.pi:
            fused -= 2 * math.pi

        out_msg = Float64()
        out_msg.data = fused
        self.publisher.publish(out_msg)
        self.get_logger().info(f'Publishing fused theta: {out_msg.data}')


def main(args=None):
    """Initialize ROS 2 and run the yaw fusion node."""
    rclpy.init(args=args)

    fused_node = ComplemantaryYawFusion()

    rclpy.spin(fused_node)

    fused_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
