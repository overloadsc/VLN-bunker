#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from cv_bridge import CvBridge
import tf2_ros
import json
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
import message_filters
import sensor_msgs_py.point_cloud2 as pc2
from sklearn.cluster import DBSCAN
from std_msgs.msg import String
import struct

class DetectionFusionNode(Node):
    def __init__(self):
        super().__init__('detection_fusion_node')
        
        # 参数声明
        self.declare_parameter('camera_frame', 'camera_link')
        self.declare_parameter('lidar_frame', 'laser')  # 改为常见的激光雷达frame
        self.declare_parameter('bev_range_x', 10.0)
        self.declare_parameter('bev_range_y', 10.0)
        self.declare_parameter('cluster_eps', 0.5)
        self.declare_parameter('cluster_min_samples', 3)
        self.declare_parameter('association_threshold', 1.5)
        self.declare_parameter('marker_height', 0.05)
        self.declare_parameter('lidar_min_range', 0.2)
        self.declare_parameter('lidar_max_range', 15.0)
        self.declare_parameter('sync_slop', 0.5)  # 增加同步容差
        
        # 获取参数
        self.camera_frame = self.get_parameter('camera_frame').value
        self.lidar_frame = self.get_parameter('lidar_frame').value
        self.bev_range_x = self.get_parameter('bev_range_x').value
        self.bev_range_y = self.get_parameter('bev_range_y').value
        self.cluster_eps = self.get_parameter('cluster_eps').value
        self.cluster_min_samples = self.get_parameter('cluster_min_samples').value
        self.association_threshold = self.get_parameter('association_threshold').value
        self.marker_height = self.get_parameter('marker_height').value
        self.lidar_min_range = self.get_parameter('lidar_min_range').value
        self.lidar_max_range = self.get_parameter('lidar_max_range').value
        self.sync_slop = self.get_parameter('sync_slop').value
        
        # 初始化
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        # 数据缓存
        self.latest_detections = None
        self.latest_depth = None
        self.latest_lidar = None
        
        # 统计计数器
        self.depth_count = 0
        self.lidar_count = 0
        self.detection_count = 0
        self.callback_count = 0
        
        # 相机内参
        self.camera_matrix = np.array([
            [615.7328491210938, 0.0, 326.0582275390625],
            [0.0, 616.4344482421875, 236.34375],
            [0.0, 0.0, 1.0]
        ])
        
        # === 方案1: 使用同步订阅器 ===
        self.use_sync = True  # 设置为False可以切换到方案2
        
        if self.use_sync:
            self.get_logger().info('📡 使用同步订阅模式')
            # 订阅器
            self.depth_sub = message_filters.Subscriber(
                self, Image, '/camera/camera/aligned_depth_to_color/image_raw')
            self.lidar_sub = message_filters.Subscriber(
                self, PointCloud2, '/lslidar_point_cloud')
            
            # 同步订阅
            self.ts = message_filters.ApproximateTimeSynchronizer(
                [self.depth_sub, self.lidar_sub],
                queue_size=10,
                slop=self.sync_slop
            )
            self.ts.registerCallback(self.sensor_sync_callback)
        else:
            # === 方案2: 使用独立订阅器 + 定时处理 ===
            self.get_logger().info('📡 使用独立订阅模式')
            self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw',
                                   self.depth_callback, 10)
            self.create_subscription(PointCloud2, '/lslidar_point_cloud',
                                   self.lidar_callback, 10)
            # 定时处理（1Hz）
            self.process_timer = self.create_timer(1.0, self.process_data)
        
        # 检测结果订阅器（两种方案都需要）
        self.detection_sub = self.create_subscription(
            String,
            '/grounding_dino/detections',
            self.detection_callback,
            10
        )
        
        # 发布器
        self.marker_pub = self.create_publisher(MarkerArray, '/detection_markers', 10)
        self.bev_pub = self.create_publisher(Image, '/detection_bev', 10)
        
        # 诊断定时器
        self.diag_timer = self.create_timer(3.0, self.print_diagnostics)
        
        # Matplotlib初始化
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        
        # 颜色映射
        self.color_map = {
            'wall': 'gray',
            'box': 'brown',
            'poster': 'orange',
            'person': 'green',
            'car': 'blue',
            'chair': 'purple',
            'table': 'pink',
        }
        
        self.color_map_rgb = {
            'wall': (0.5, 0.5, 0.5),
            'box': (0.6, 0.3, 0.1),
            'poster': (1.0, 0.5, 0.0),
            'person': (0.0, 1.0, 0.0),
            'car': (0.0, 0.0, 1.0),
            'chair': (0.5, 0.0, 0.5),
            'table': (1.0, 0.75, 0.8),
        }
        
        self.get_logger().info('=' * 70)
        self.get_logger().info('🚀 Detection Fusion Node (单线激光雷达 BEV 2D) 已启动!')
        self.get_logger().info(f'📷 相机内参已加载')
        self.get_logger().info(f'🗺️  BEV范围: X=±{self.bev_range_x}m, Y=±{self.bev_range_y}m')
        self.get_logger().info(f'🔗 关联阈值: {self.association_threshold}m')
        self.get_logger().info(f'📦 2D标记高度: {self.marker_height}m')
        self.get_logger().info(f'🎯 激光雷达范围: {self.lidar_min_range}m ~ {self.lidar_max_range}m')
        self.get_logger().info(f'⚙️  激光雷达frame: {self.lidar_frame}')
        self.get_logger().info('=' * 70)
    
    # ========== 独立回调函数（方案2） ==========
    def depth_callback(self, msg):
        self.latest_depth = msg
        self.depth_count += 1
    
    def lidar_callback(self, msg):
        self.latest_lidar = msg
        self.lidar_count += 1
    
    def detection_callback(self, msg):
        try:
            self.latest_detections = json.loads(msg.data)
            self.detection_count += 1
            num_objs = len(self.latest_detections.get('result', {}).get('objects', []))
            self.get_logger().info(f'✅ 收到检测结果: {num_objs} 个物体')
        except Exception as e:
            self.get_logger().error(f'解析检测结果错误: {e}')
    
    # ========== 同步回调（方案1） ==========
    def sensor_sync_callback(self, depth_msg, lidar_msg):
        self.depth_count += 1
        self.lidar_count += 1
        self.callback_count += 1
        
        self.get_logger().info(f'🔄 触发同步回调 #{self.callback_count}')
        
        # 处理数据
        self.process_sensor_data(depth_msg, lidar_msg)
    
    # ========== 定时处理（方案2） ==========
    def process_data(self):
        if self.latest_depth is None or self.latest_lidar is None:
            self.get_logger().warn('⚠️  等待传感器数据...')
            return
        
        self.callback_count += 1
        self.get_logger().info(f'🔄 触发定时处理 #{self.callback_count}')
        
        # 处理数据
        self.process_sensor_data(self.latest_depth, self.latest_lidar)
    
    # ========== 核心处理函数 ==========
    def process_sensor_data(self, depth_msg, lidar_msg):
        try:
            # 检查检测结果
            if not self.latest_detections:
                self.get_logger().warn('⚠️  等待检测结果...')
                # 即使没有检测结果，也发布点云可视化
                self.publish_pointcloud_only(lidar_msg)
                return
            
            # 转换深度图
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, '16UC1')
            if depth_image.ndim == 1:
                depth_image = depth_image.reshape((depth_msg.height, depth_msg.width))
            
            if depth_image.ndim != 2:
                self.get_logger().error(f'深度图维度错误: {depth_image.shape}')
                return
            
            # 解析检测结果
            detections = self.parse_detections(self.latest_detections)
            self.get_logger().info(f'📋 解析到 {len(detections)} 个检测结果')
            
            # 转换为3D
            objects_3d = self.detections_to_3d(detections, depth_image)
            self.get_logger().info(f'🎯 有效3D物体: {len(objects_3d)}')
            
            # 聚类点云
            clusters = self.cluster_pointcloud(lidar_msg)
            self.get_logger().info(f'🔍 点云聚类: {len(clusters)}')
            
            # 关联
            associations = self.associate_detections_clusters(objects_3d, clusters)
            self.get_logger().info(f'🔗 关联结果: {len(associations)}')
            
            # 生成BEV
            bev_image = self.generate_bev(objects_3d, clusters, associations)
            self.publish_bev(bev_image)
            
            # 发布标记
            self.publish_markers_2d(associations, objects_3d, clusters)
            
            self.get_logger().info(
                f'✅ 处理完成: 检测={len(objects_3d)} | 聚类={len(clusters)} | 关联={len(associations)}'
            )
            
        except Exception as e:
            self.get_logger().error(f'❌ 处理错误: {e}')
            import traceback
            self.get_logger().error(traceback.format_exc())
    
    def publish_pointcloud_only(self, lidar_msg):
        """仅发布点云可视化（没有检测结果时）"""
        try:
            clusters = self.cluster_pointcloud(lidar_msg)
            if len(clusters) > 0:
                self.publish_markers_2d([], [], clusters)
                self.get_logger().info(f'📦 发布了 {len(clusters)} 个点云聚类标记')
        except Exception as e:
            self.get_logger().error(f'发布点云标记失败: {e}')
    
    def print_diagnostics(self):
        """打印诊断信息"""
        self.get_logger().info(
            f'📊 统计 - 深度图: {self.depth_count}/3秒 | '
            f'点云: {self.lidar_count}/3秒 | '
            f'检测: {self.detection_count}/3秒 | '
            f'回调: {self.callback_count}'
        )
        
        # 检查是否有检测结果
        if self.latest_detections:
            num_objs = len(self.latest_detections.get('result', {}).get('objects', []))
            self.get_logger().info(f'💾 缓存的检测结果: {num_objs} 个物体')
        else:
            self.get_logger().warn('⚠️  没有缓存的检测结果')
    
    def parse_detections(self, detection_data):
        """解析检测结果"""
        detections = []
        result = detection_data.get('result', {})
        objects = result.get('objects', [])
        
        for obj in objects:
            bbox = obj.get('bbox', [])
            if len(bbox) != 4:
                continue
            
            detections.append({
                'bbox': bbox,
                'category': obj.get('category', 'unknown'),
                'score': obj.get('score', 0.0)
            })
        
        return detections
    
    def detections_to_3d(self, detections, depth_image):
        """将2D检测框转换为3D位置"""
        objects_3d = []
        h, w = depth_image.shape
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            
            center_x = int((x1 + x2) / 2)
            bottom_y = int(y2)
            
            center_x = np.clip(center_x, 0, w - 1)
            bottom_y = np.clip(bottom_y, 0, h - 1)
            
            depth = depth_image[bottom_y, center_x] / 1000.0
            
            if depth <= 0 or depth > 15.0:
                continue
            
            fx = self.camera_matrix[0, 0]
            fy = self.camera_matrix[1, 1]
            cx = self.camera_matrix[0, 2]
            cy = self.camera_matrix[1, 2]
            
            x_cam = (center_x - cx) * depth / fx
            y_cam = (bottom_y - cy) * depth / fy
            z_cam = depth
            
            bbox_width_px = x2 - x1
            bbox_height_px = y2 - y1
            
            obj_width = (bbox_width_px * depth) / fx
            obj_depth = (bbox_height_px * depth) / fy * 0.5
            
            objects_3d.append({
                'position': np.array([x_cam, y_cam, z_cam]),
                'position_2d': np.array([x_cam, z_cam]),
                'size_2d': np.array([obj_width, obj_depth]),
                'category': det['category'],
                'score': det['score'],
                'bbox': det['bbox']
            })
        
        return objects_3d
    
    def cluster_pointcloud(self, lidar_msg):
        """聚类点云"""
        try:
            points_list = []
            for point in pc2.read_points(lidar_msg, field_names=("x", "y", "z"), skip_nans=True):
                points_list.append([point[0], point[1], point[2]])
            
            if len(points_list) == 0:
                return self.cluster_pointcloud_alternative(lidar_msg)
            
            points = np.array(points_list)
            
        except Exception as e:
            return self.cluster_pointcloud_alternative(lidar_msg)
        
        if points.ndim != 2 or points.shape[1] != 3:
            self.get_logger().error(f'点云维度错误: {points.shape}')
            return []
        
        # 过滤
        distances = np.linalg.norm(points[:, :2], axis=1)
        valid_mask = (distances >= self.lidar_min_range) & (distances <= self.lidar_max_range)
        points = points[valid_mask]
        
        if len(points) == 0:
            return []
        
        # 聚类
        xy_points = points[:, :2]
        db = DBSCAN(eps=self.cluster_eps, min_samples=self.cluster_min_samples).fit(xy_points)
        
        clusters = []
        for label in set(db.labels_):
            if label == -1:
                continue
            
            mask = db.labels_ == label
            cluster_points = points[mask]
            cluster_points_2d = xy_points[mask]
            
            center = np.mean(cluster_points, axis=0)
            center_2d = np.mean(cluster_points_2d, axis=0)
            min_xy = np.min(cluster_points_2d, axis=0)
            max_xy = np.max(cluster_points_2d, axis=0)
            size_2d = max_xy - min_xy
            
            clusters.append({
                'points': cluster_points,
                'center': center,
                'center_2d': center_2d,
                'min_xy': min_xy,
                'max_xy': max_xy,
                'size_2d': size_2d,
                'size': len(cluster_points),
                'label': label
            })
        
        return clusters
    
    def cluster_pointcloud_alternative(self, lidar_msg):
        """备用点云解析"""
        try:
            point_step = lidar_msg.point_step
            data = lidar_msg.data
            
            x_offset = None
            y_offset = None
            z_offset = None
            
            for field in lidar_msg.fields:
                if field.name == 'x':
                    x_offset = field.offset
                elif field.name == 'y':
                    y_offset = field.offset
                elif field.name == 'z':
                    z_offset = field.offset
            
            if x_offset is None or y_offset is None or z_offset is None:
                return []
            
            points_list = []
            num_points = lidar_msg.width * lidar_msg.height
            
            for i in range(num_points):
                base_offset = i * point_step
                x = struct.unpack_from('f', data, base_offset + x_offset)[0]
                y = struct.unpack_from('f', data, base_offset + y_offset)[0]
                z = struct.unpack_from('f', data, base_offset + z_offset)[0]
                
                if not (np.isnan(x) or np.isnan(y) or np.isnan(z)):
                    points_list.append([x, y, z])
            
            if len(points_list) == 0:
                return []
            
            points = np.array(points_list)
            
            # 继续聚类
            distances = np.linalg.norm(points[:, :2], axis=1)
            valid_mask = (distances >= self.lidar_min_range) & (distances <= self.lidar_max_range)
            points = points[valid_mask]
            
            if len(points) == 0:
                return []
            
            xy_points = points[:, :2]
            db = DBSCAN(eps=self.cluster_eps, min_samples=self.cluster_min_samples).fit(xy_points)
            
            clusters = []
            for label in set(db.labels_):
                if label == -1:
                    continue
                
                mask = db.labels_ == label
                cluster_points = points[mask]
                cluster_points_2d = xy_points[mask]
                
                center = np.mean(cluster_points, axis=0)
                center_2d = np.mean(cluster_points_2d, axis=0)
                min_xy = np.min(cluster_points_2d, axis=0)
                max_xy = np.max(cluster_points_2d, axis=0)
                size_2d = max_xy - min_xy
                
                clusters.append({
                    'points': cluster_points,
                    'center': center,
                    'center_2d': center_2d,
                    'min_xy': min_xy,
                    'max_xy': max_xy,
                    'size_2d': size_2d,
                    'size': len(cluster_points),
                    'label': label
                })
            
            return clusters
            
        except Exception as e:
            self.get_logger().error(f'备用方法失败: {e}')
            return []
    
    def associate_detections_clusters(self, objects_3d, clusters):
        """关联物体与聚类"""
        associations = []
        
        for obj in objects_3d:
            obj_pos_2d = obj['position_2d']
            min_dist = float('inf')
            best_cluster = None
            
            for cluster in clusters:
                cluster_pos_2d = cluster['center_2d']
                dist = np.linalg.norm(obj_pos_2d - cluster_pos_2d)
                
                if dist < self.association_threshold and dist < min_dist:
                    min_dist = dist
                    best_cluster = cluster
            
            if best_cluster is not None:
                associations.append({
                    'object': obj,
                    'cluster': best_cluster,
                    'distance': min_dist
                })
        
        return associations
    
    def generate_bev(self, objects_3d, clusters, associations):
        """生成BEV图"""
        self.ax.clear()
        
        self.ax.set_xlim(-self.bev_range_x, self.bev_range_x)
        self.ax.set_ylim(-self.bev_range_y, self.bev_range_y)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('X (meters)', fontsize=12)
        self.ax.set_ylabel('Y (meters)', fontsize=12)
        self.ax.set_title('BEV - Detection & LiDAR Fusion', fontsize=14, fontweight='bold')
        
        self.ax.plot(0, 0, 'r*', markersize=15, label='Origin', zorder=10)
        
        # 绘制聚类
        for cluster in clusters:
            points = cluster['points'][:, :2]
            self.ax.scatter(points[:, 0], points[:, 1], 
                          c='lightgray', s=10, alpha=0.6, zorder=1)
            
            min_xy = cluster['min_xy']
            max_xy = cluster['max_xy']
            width = max_xy[0] - min_xy[0]
            height = max_xy[1] - min_xy[1]
            rect = patches.Rectangle(min_xy, width, height, 
                                    linewidth=1, edgecolor='gray', 
                                    facecolor='none', linestyle='--', zorder=2)
            self.ax.add_patch(rect)
        
        # 绘制检测物体
        associated_objects = {id(a['object']): a for a in associations}
        
        for obj in objects_3d:
            pos_2d = obj['position_2d']
            size_2d = obj['size_2d']
            category = obj['category']
            score = obj['score']
            
            color = self.color_map.get(category.lower(), 'cyan')
            is_associated = id(obj) in associated_objects
            alpha = 0.7 if is_associated else 0.4
            linewidth = 2.5 if is_associated else 1.5
            
            rect_x = pos_2d[0] - size_2d[0] / 2
            rect_y = pos_2d[1] - size_2d[1] / 2
            rect = patches.Rectangle((rect_x, rect_y), size_2d[0], size_2d[1],
                                    linewidth=linewidth, edgecolor=color,
                                    facecolor=color, alpha=alpha, zorder=3)
            self.ax.add_patch(rect)
            
            marker = 'o' if is_associated else 'x'
            self.ax.scatter(pos_2d[0], pos_2d[1], 
                          c=color, s=100, marker=marker, 
                          edgecolors='black', linewidths=1.5, zorder=4)
            
            label_text = f'{category}\n{score:.2f}'
            self.ax.annotate(label_text, (pos_2d[0], pos_2d[1]),
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=9, fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.9))
        
        # 关联线
        for assoc in associations:
            obj_pos = assoc['object']['position_2d']
            cluster_center = assoc['cluster']['center_2d']
            self.ax.plot([obj_pos[0], cluster_center[0]], 
                        [obj_pos[1], cluster_center[1]],
                        'g--', linewidth=2, alpha=0.7, zorder=2)
        
        info_text = f'Objects: {len(objects_3d)} | Clusters: {len(clusters)} | Assoc: {len(associations)}'
        self.ax.text(0.02, 0.98, info_text, transform=self.ax.transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        self.fig.canvas.draw()
        bev_image = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
        bev_image = bev_image.reshape(self.fig.canvas.get_width_height()[::-1] + (3,))
        
        return bev_image
    
    def publish_bev(self, bev_image):
        """发布BEV图"""
        try:
            bev_msg = self.bridge.cv2_to_imgmsg(bev_image, encoding='rgb8')
            self.bev_pub.publish(bev_msg)
        except Exception as e:
            self.get_logger().error(f'发布BEV错误: {e}')
    
    def publish_markers_2d(self, associations, objects_3d, clusters):
        """发布2D标记"""
        marker_array = MarkerArray()
        marker_id = 0
        
        # 关联物体
        for assoc in associations:
            obj = assoc['object']
            cluster = assoc['cluster']
            
            min_xy = cluster['min_xy']
            max_xy = cluster['max_xy']
            center_2d = cluster['center_2d']
            size_2d = cluster['size_2d']
            
            # 矩形框
            marker = Marker()
            marker.header.frame_id = self.lidar_frame
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "detection_boxes"
            marker.id = marker_id
            marker_id += 1
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            
            p1 = Point(x=float(min_xy[0]), y=float(min_xy[1]), z=self.marker_height)
            p2 = Point(x=float(max_xy[0]), y=float(min_xy[1]), z=self.marker_height)
            p3 = Point(x=float(max_xy[0]), y=float(max_xy[1]), z=self.marker_height)
            p4 = Point(x=float(min_xy[0]), y=float(max_xy[1]), z=self.marker_height)
            
            marker.points = [p1, p2, p3, p4, p1]
            marker.scale.x = 0.05
            
            rgb = self.color_map_rgb.get(obj['category'].lower(), (0.0, 1.0, 1.0))
            marker.color.r = float(rgb[0])
            marker.color.g = float(rgb[1])
            marker.color.b = float(rgb[2])
            marker.color.a = 0.9
            
            marker_array.markers.append(marker)
            
            # 填充
            filled_marker = Marker()
            filled_marker.header = marker.header
            filled_marker.ns = "detection_boxes_filled"
            filled_marker.id = marker_id
            marker_id += 1
            filled_marker.type = Marker.CUBE
            filled_marker.action = Marker.ADD
            
            filled_marker.pose.position.x = float(center_2d[0])
            filled_marker.pose.position.y = float(center_2d[1])
            filled_marker.pose.position.z = self.marker_height / 2
            
            filled_marker.scale.x = float(max(size_2d[0], 0.1))
            filled_marker.scale.y = float(max(size_2d[1], 0.1))
            filled_marker.scale.z = self.marker_height
            
            filled_marker.color.r = float(rgb[0])
            filled_marker.color.g = float(rgb[1])
            filled_marker.color.b = float(rgb[2])
            filled_marker.color.a = 0.3
            
            marker_array.markers.append(filled_marker)
            
            # 文本
            text_marker = Marker()
            text_marker.header = marker.header
            text_marker.ns = "detection_labels"
            text_marker.id = marker_id
            marker_id += 1
            text_marker.type = Marker.TEXT_VIEW_FACING
            text_marker.action = Marker.ADD
            
            text_marker.pose.position.x = float(center_2d[0])
            text_marker.pose.position.y = float(center_2d[1])
            text_marker.pose.position.z = 0.5
            
            text_marker.text = f"{obj['category']}\n{obj['score']:.2f}"
            text_marker.scale.z = 0.25
            text_marker.color.r = 1.0
            text_marker.color.g = 1.0
            text_marker.color.b = 1.0
            text_marker.color.a = 1.0
            
            marker_array.markers.append(text_marker)
        
        # 未关联聚类
        associated_cluster_ids = {id(a['cluster']) for a in associations}
        for cluster in clusters:
            if id(cluster) in associated_cluster_ids:
                continue
            
            min_xy = cluster['min_xy']
            max_xy = cluster['max_xy']
            
            marker = Marker()
            marker.header.frame_id = self.lidar_frame
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "cluster_boxes"
            marker.id = marker_id
            marker_id += 1
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            
            p1 = Point(x=float(min_xy[0]), y=float(min_xy[1]), z=self.marker_height)
            p2 = Point(x=float(max_xy[0]), y=float(min_xy[1]), z=self.marker_height)
            p3 = Point(x=float(max_xy[0]), y=float(max_xy[1]), z=self.marker_height)
            p4 = Point(x=float(min_xy[0]), y=float(max_xy[1]), z=self.marker_height)
            
            marker.points = [p1, p2, p3, p4, p1]
            marker.scale.x = 0.02
            
            marker.color.r = 0.5
            marker.color.g = 0.5
            marker.color.b = 0.5
            marker.color.a = 0.4
            
            marker_array.markers.append(marker)
        
        # 发布
        if len(marker_array.markers) > 0:
            self.marker_pub.publish(marker_array)
            self.get_logger().info(f'📤 发布 {len(marker_array.markers)} 个标记')
        else:
            self.get_logger().warn('⚠️  没有标记可发布')
    
    def __del__(self):
        plt.close('all')

def main(args=None):
    rclpy.init(args=args)
    node = DetectionFusionNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\n🛑 节点已停止')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()