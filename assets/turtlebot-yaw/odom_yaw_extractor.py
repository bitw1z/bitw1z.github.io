""" Node to extract Yaw from odom data"""

import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from nav_msgs.msg import Odometry
from tf_transformations import euler_from_quaternion



class OdomYawExtractor(Node):
    """Node to extract Yaw from odom data"""
    def __init__(self):
        super().__init__('odom_yaw_extractor')
        self.subscription = self.create_subscription(
            Odometry,
            '/odom',
            self.listener_callback,
            10)
        self.publisher_ = self.create_publisher(Float64, '/yaw/odom', 10)

    def listener_callback(self, msg):
        """extract yaw from published odom data"""
        orientation = msg.pose.pose.orientation
        quat = (
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        )
        _, _, yaw = euler_from_quaternion(quat)
        yaw = yaw % (2 * math.pi)
        if yaw > math.pi:
            yaw = yaw - (2*math.pi)

        out_msg = Float64()
        out_msg.data = yaw
        self.publisher_.publish(out_msg)
        self.get_logger().info(f'Publishing yaw: {out_msg.data}')

def main(args=None):
    """main function to spin the node"""
    rclpy.init(args=args)

    node = OdomYawExtractor()

    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
