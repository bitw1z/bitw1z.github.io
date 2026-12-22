'''Integrate angular velocity in z direction from IMU measurements to estimate yaw'''

import math
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64

class ImuYawIntegrator(Node):
    '''ROS2 node that estimates yaw from angular velocity in IMU measurements'''

    def __init__(self):
        '''Initialize the node, subscription, and publisher'''
        self.theta = 0
        self.previous_time = None
        super().__init__('imu_yaw_integrator')
        self.subscription = self.create_subscription(Imu, '/imu', self.imu_callback, 10)
        self.publisher = self.create_publisher(Float64, '/yaw/imu', 10)

    def imu_callback(self, msg):
        '''Integrate the angular velocity'''
        self.get_logger().info(
            f'Angular velocity z: "{msg.angular_velocity.z}"/n'
        )

        current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self.previous_time is None:
            self.previous_time = current_time
            return

        self.get_logger().info(
            f'Current time stamp: "{current_time}"/n'
        )

        delta_t = current_time - self.previous_time
        self.theta += msg.angular_velocity.z * delta_t
        self.theta = (self.theta + math.pi) % (2 * math.pi) - math.pi
        self.previous_time = current_time

        yaw_msg = Float64()
        yaw_msg.data = self.theta
        self.publisher.publish(yaw_msg)

        self.get_logger().info(
            f'Final yaw angle: "{yaw_msg.data}"/n'
        )

def main(args=None):
    """Initialize ROS 2 and run the IMU yaw integrator node."""
    rclpy.init(args=args)

    imu_node = ImuYawIntegrator()

    rclpy.spin(imu_node)

    imu_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
