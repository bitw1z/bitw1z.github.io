import math
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64
from nav_msgs.msg import Odometry
from tf_transformations import euler_from_quaternion

class ComplemantaryYawFusion(Node):

    def __init__(self):
        super().__init__('complemantary_yaw_fusion')
        
        self.imu_subscription = self.create_subscription(Imu, '/yaw/imu', self.imu_callback, 10)
        self.odom_subscription = self.create_subscription(Odometry, '/yaw/odom', self.odom_callback, 10)
        
        self.imu_theta = 0 
        self.odom_theta = 0 
        
        self.publisher = self.create_publisher(Float64, '/yaw/fused', 10)
        
    def imu_callback(self, msg): 
        alpha = 0.5
        self.imu_theta = msg.data 
        if self.odom_theta is not None:
            fused = alpha * self.imu_theta + (1 - alpha) * self.odom_theta
            fused = fused % (2 * math.pi)
            if fused > math.pi: 
                fused = fused - 2 * math.pi
        
        out_msg = Float64()
        out_msg.data = fused
        self.publisher_.publish(out_msg)
        self.get_logger().info(f'Publishing fused theta: {out_msg.data}')
        
    def odom_callback(self, msg): 
        alpha = 0.5
        self.odom_theta = msg.data 
        if self.imu_theta is not None:
            fused = alpha * self.imu_theta + (1 - alpha) * self.odom_theta
            fused = fused % (2 * math.pi)
            if fused > math.pi: 
                fused = fused - 2 * math.pi
                
        out_msg = Float64()
        out_msg.data = fused
        self.publisher_.publish(out_msg)
        self.get_logger().info(f'Publishing fused theta: {out_msg.data}')

def main(args=None):
    """Initialize ROS 2 and run the IMU yaw integrator node."""
    rclpy.init(args=args)

    fused_node = ComplemantaryYawFusion()

    rclpy.spin(fused_node)

    fused_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
