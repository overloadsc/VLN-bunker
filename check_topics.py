#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String

class TopicChecker(Node):
    def __init__(self):
        super().__init__('topic_checker')
        
        self.depth_count = 0
        self.lidar_count = 0
        self.detection_count = 0
        
        self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw', 
                                self.depth_cb, 10)
        self.create_subscription(PointCloud2, '/lslidar_point_cloud', 
                                self.lidar_cb, 10)
        self.create_subscription(String, '/grounding_dino/detections', 
                                self.detection_cb, 10)
        
        self.timer = self.create_timer(2.0, self.report)
        
        self.get_logger().info('🔍 话题检查器已启动...')
    
    def depth_cb(self, msg):
        self.depth_count += 1
    
    def lidar_cb(self, msg):
        self.lidar_count += 1
    
    def detection_cb(self, msg):
        self.detection_count += 1
    
    def report(self):
        self.get_logger().info(
            f'📊 深度图: {self.depth_count} | 点云: {self.lidar_count} | 检测: {self.detection_count}'
        )
        self.depth_count = 0
        self.lidar_count = 0
        self.detection_count = 0

def main():
    rclpy.init()
    node = TopicChecker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()