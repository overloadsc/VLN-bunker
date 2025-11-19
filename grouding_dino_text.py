#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import base64
import requests
import json
import time
from enum import Enum
from typing import Optional, Dict, Any
from std_msgs.msg import String

class TaskStatus(Enum):
    """任务状态枚举"""
    PENDING = "pending"
    PROCESSING = "processing"
    SUCCESS = "success"
    FAILED = "failed"
    UNKNOWN = "unknown"

class GroundingDinoAsyncClient(Node):
    def __init__(self):
        super().__init__('grounding_dino_async_client')
        
        # 声明参数
        self.declare_parameter('api_key', '7c80b1f52b2a5d0126d9f40aeca659e9')
        self.declare_parameter('detection_interval', 30.0)
        self.declare_parameter('poll_interval', 0.5)
        self.declare_parameter('max_poll_attempts', 60)
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('prompt_text', 'wall.box.poster')
        self.declare_parameter('bbox_threshold', 0.25)
        self.declare_parameter('iou_threshold', 0.8)
        self.declare_parameter('model', 'GroundingDino-1.5-Pro')
        self.declare_parameter('image_quality', 85)
        self.declare_parameter('enable_visualization', False)  # 🆕 可视化开关
        
        # 获取参数
        self.api_key = self.get_parameter('api_key').value
        self.detection_interval = self.get_parameter('detection_interval').value
        self.poll_interval = self.get_parameter('poll_interval').value
        self.max_poll_attempts = self.get_parameter('max_poll_attempts').value
        self.image_topic = self.get_parameter('image_topic').value
        self.prompt_text = self.get_parameter('prompt_text').value
        self.bbox_threshold = self.get_parameter('bbox_threshold').value
        self.iou_threshold = self.get_parameter('iou_threshold').value
        self.model = self.get_parameter('model').value
        self.image_quality = self.get_parameter('image_quality').value
        self.enable_visualization = self.get_parameter('enable_visualization').value  # 🆕
        
        # API 端点
        self.create_task_url = "https://api.deepdataspace.com/v2/task/grounding_dino/detection"
        self.query_task_url = "https://api.deepdataspace.com/v2/task_status/{task_uuid}"
        
        # 初始化
        self.bridge = CvBridge()
        self.latest_image = None
        self.detection_count = 0
        self.success_count = 0
        self.failed_count = 0
        self.publish_count = 0
        
        # 订阅图像话题
        self.subscription = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            10
        )
        
        # 创建发布器
        self.detection_pub = self.create_publisher(
            String,
            '/grounding_dino/detections',
            10
        )
        
        # 创建定时器进行周期性检测
        self.timer = self.create_timer(self.detection_interval, self.detection_callback)
        
        # 🆕 创建参数变化回调（支持动态修改）
        self.add_on_set_parameters_callback(self.parameter_callback)
        
        self.get_logger().info('=' * 70)
        self.get_logger().info('🚀 DeepDataSpace Grounding DINO 异步客户端已启动')
        self.get_logger().info(f'📡 API Key: {self.api_key[:8]}...{self.api_key[-8:]}')
        self.get_logger().info(f'📷 订阅话题: {self.image_topic}')
        self.get_logger().info(f'📤 发布话题: /grounding_dino/detections')
        self.get_logger().info(f'🎯 检测提示词: {self.prompt_text}')
        self.get_logger().info(f'⏱️  检测间隔: {self.detection_interval}s | 轮询间隔: {self.poll_interval}s')
        self.get_logger().info(f'🤖 模型: {self.model}')
        self.get_logger().info(f'🖼️  OpenCV可视化: {"✅ 已启用" if self.enable_visualization else "❌ 已禁用"}')  # 🆕
        self.get_logger().info('=' * 70)
        
        if self.enable_visualization:
            self.get_logger().info('💡 提示: 按 ESC 或 Q 键关闭可视化窗口')
            self.get_logger().info('💡 动态关闭: ros2 param set /grounding_dino_async_client enable_visualization false')
    
    def parameter_callback(self, params):
        """🆕 参数变化回调"""
        for param in params:
            if param.name == 'enable_visualization':
                old_value = self.enable_visualization
                self.enable_visualization = param.value
                
                if old_value != self.enable_visualization:
                    if self.enable_visualization:
                        self.get_logger().info('✅ OpenCV可视化已启用')
                    else:
                        self.get_logger().info('❌ OpenCV可视化已禁用，关闭窗口...')
                        cv2.destroyAllWindows()
        
        return rclpy.parameter.SetParametersResult(successful=True)
    
    def image_callback(self, msg: Image):
        """保存最新的图像"""
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'❌ 图像转换错误: {str(e)}')
    
    def image_to_base64(self, image) -> str:
        """将 OpenCV 图像转换为 base64 字符串"""
        _, buffer = cv2.imencode('.jpg', image, 
                                [cv2.IMWRITE_JPEG_QUALITY, self.image_quality])
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        return img_base64
    
    def create_detection_task(self, image_base64: str) -> Optional[str]:
        """创建检测任务"""
        payload = {
            "model": self.model,
            "image": f"data:image/jpeg;base64,{image_base64}",
            "prompt": {
                "type": "text",
                "text": self.prompt_text
            },
            "targets": ["bbox"],
            "bbox_threshold": self.bbox_threshold,
            "iou_threshold": self.iou_threshold
        }
        
        headers = {
            'Content-Type': 'application/json',
            'token': self.api_key
        }
        
        try:
            self.get_logger().info('📤 创建检测任务...')
            response = requests.post(
                self.create_task_url,
                data=json.dumps(payload),
                headers=headers,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                
                if result.get('code') == 0:
                    data = result.get('data', {})
                    task_uuid = data.get('task_uuid') or data.get('uuid')
                    
                    if task_uuid:
                        self.get_logger().info(f'✅ 任务创建成功: {task_uuid}')
                        return task_uuid
                    else:
                        self.get_logger().error(f'❌ 响应中没有 task_uuid: {result}')
                else:
                    self.get_logger().error(
                        f'❌ API 返回错误码: {result.get("code")} - {result.get("msg")}'
                    )
            elif response.status_code == 401:
                self.get_logger().error('❌ API Key 认证失败！请检查您的 API Key')
            elif response.status_code == 429:
                self.get_logger().error('❌ API 调用频率超限，请稍后再试')
            else:
                self.get_logger().error(
                    f'❌ 创建任务失败: {response.status_code} - {response.text}'
                )
                
        except requests.exceptions.Timeout:
            self.get_logger().error('❌ 创建任务超时（30秒）')
        except requests.exceptions.ConnectionError:
            self.get_logger().error('❌ 网络连接错误，请检查网络')
        except Exception as e:
            self.get_logger().error(f'❌ 创建任务异常: {str(e)}')
        
        return None
    
    def query_task_status(self, task_uuid: str) -> Dict[str, Any]:
        """查询任务状态"""
        url = self.query_task_url.format(task_uuid=task_uuid)
        headers = {'token': self.api_key}
        
        try:
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                result = response.json()
                return result
            else:
                self.get_logger().error(
                    f'❌ 查询任务状态失败: {response.status_code} - {response.text}'
                )
                return {'code': -1, 'msg': 'Query failed'}
                
        except Exception as e:
            self.get_logger().error(f'❌ 查询任务状态异常: {str(e)}')
            return {'code': -1, 'msg': str(e)}
    
    def wait_for_task_completion(self, task_uuid: str) -> Optional[Dict[str, Any]]:
        """等待任务完成（轮询）"""
        self.get_logger().info(f'⏳ 等待任务完成: {task_uuid}')
        
        for attempt in range(self.max_poll_attempts):
            time.sleep(self.poll_interval)
            
            result = self.query_task_status(task_uuid)
            
            if result.get('code') != 0:
                self.get_logger().error(
                    f'❌ 查询失败: {result.get("msg")} (尝试 {attempt + 1}/{self.max_poll_attempts})'
                )
                continue
            
            data = result.get('data', {})
            status = data.get('status', 'unknown')
            
            if status == 'success':
                self.get_logger().info(f'✅ 任务完成！(耗时: {(attempt + 1) * self.poll_interval:.1f}s)')
                return data
            elif status == 'failed':
                error_msg = data.get('error', 'Unknown error')
                self.get_logger().error(f'❌ 任务失败: {error_msg}')
                return None
            elif status in ['pending', 'processing']:
                if (attempt + 1) % 10 == 0:
                    self.get_logger().info(
                        f'⏳ 任务处理中... ({status}) [{attempt + 1}/{self.max_poll_attempts}]'
                    )
            else:
                self.get_logger().warn(f'⚠️  未知状态: {status}')
        
        self.get_logger().error(
            f'❌ 任务超时: 超过 {self.max_poll_attempts * self.poll_interval:.1f}s 仍未完成'
        )
        return None
    
    def detection_callback(self):
        """定时检测回调"""
        if self.latest_image is None:
            self.get_logger().warn('⚠️  还没有接收到图像，等待中...')
            return
        
        self.detection_count += 1
        self.get_logger().info(f'\n{"="*70}')
        self.get_logger().info(f'🔍 开始检测 #{self.detection_count}')
        self.get_logger().info(f'{"="*70}')
        
        try:
            # 1. 转换图像为 base64
            image_base64 = self.image_to_base64(self.latest_image)
            self.get_logger().info(f'📊 图像大小: {len(image_base64)} 字节 (base64)')
            
            # 2. 创建检测任务
            task_uuid = self.create_detection_task(image_base64)
            if not task_uuid:
                self.failed_count += 1
                self.get_logger().error('❌ 创建任务失败')
                return
            
            # 3. 等待任务完成
            result = self.wait_for_task_completion(task_uuid)
            if not result:
                self.failed_count += 1
                self.get_logger().error('❌ 获取任务结果失败')
                return
            
            # 4. 处理结果
            self.success_count += 1
            self.process_detection_result(result)
            
            # 5. 显示统计信息
            self.get_logger().info(
                f'📈 统计: 总计={self.detection_count} | '
                f'成功={self.success_count} | 失败={self.failed_count} | '
                f'发布={self.publish_count}'
            )
            
        except Exception as e:
            self.failed_count += 1
            self.get_logger().error(f'❌ 检测过程异常: {str(e)}')
            import traceback
            self.get_logger().error(traceback.format_exc())
    
    def process_detection_result(self, result_data: Dict[str, Any]):
        """处理并可视化检测结果"""
        if self.latest_image is None:
            return
        
        # 发布检测结果到ROS话题
        try:
            msg = String()
            msg.data = json.dumps(result_data)
            self.detection_pub.publish(msg)
            self.publish_count += 1
            
            num_objs = len(result_data.get('result', {}).get('objects', []))
            self.get_logger().info(f'📤 已发布检测结果到话题: {num_objs} 个物体 (第 {self.publish_count} 次)')
            
        except Exception as e:
            self.get_logger().error(f'❌ 发布检测结果失败: {str(e)}')
            import traceback
            self.get_logger().error(traceback.format_exc())
        
        # 🆕 检查是否启用可视化
        if not self.enable_visualization:
            return  # 不进行OpenCV绘制和显示
        
        # 复制图像用于绘制
        vis_image = self.latest_image.copy()
        h, w = vis_image.shape[:2]
        
        # 解析检测结果
        result = result_data.get('result', {})
        objects = result.get('objects', [])
        
        if len(objects) == 0:
            self.get_logger().info('ℹ️  未检测到任何对象')
            cv2.putText(vis_image, 'No objects detected', (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        else:
            self.get_logger().info(f'🎯 检测到 {len(objects)} 个对象：')
        
        # 定义颜色映射（BGR格式）
        color_map = {
            'cat': (0, 255, 255),
            'dog': (255, 144, 30),
            'person': (0, 255, 0),
            'wall': (128, 128, 128),
            'door': (255, 0, 0),
            'window': (255, 255, 0),
            'car': (255, 0, 255),
            'bicycle': (0, 165, 255),
            'box': (0, 128, 255),
            'cardboard box': (0, 128, 255),
            'poster': (0, 165, 255),
        }
        default_color = (0, 165, 255)
        
        for idx, obj in enumerate(objects):
            try:
                bbox = obj.get('bbox')
                category = obj.get('category', 'unknown')
                score = obj.get('score', 0.0)
                
                if not bbox or len(bbox) != 4:
                    continue
                
                x1, y1, x2, y2 = map(int, bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                color = color_map.get(category.lower(), default_color)
                
                thickness = 3
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, thickness)
                
                label = f'{category}: {score:.2f}'
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                font_thickness = 2
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, font, font_scale, font_thickness
                )
                
                label_y1 = max(y1 - text_h - baseline - 10, 0)
                label_y2 = y1
                cv2.rectangle(vis_image, 
                            (x1, label_y1), 
                            (x1 + text_w + 10, label_y2),
                            color, -1)
                
                text_y = y1 - 8 if y1 > text_h + 10 else y1 + text_h + 8
                cv2.putText(vis_image, label, (x1 + 5, text_y),
                           font, font_scale, (255, 255, 255), font_thickness)
                
                obj_width = x2 - x1
                obj_height = y2 - y1
                
                self.get_logger().info(
                    f'  [{idx+1}] {category}: {score:.3f} | '
                    f'位置: ({x1},{y1})-({x2},{y2}) | '
                    f'大小: {obj_width}×{obj_height}px'
                )
                
            except Exception as e:
                self.get_logger().error(f'❌ 绘制对象 #{idx+1} 时出错: {str(e)}')
        
        # 添加顶部信息栏
        info_bg_height = 40
        overlay = vis_image.copy()
        cv2.rectangle(overlay, (0, 0), (w, info_bg_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, vis_image, 0.4, 0, vis_image)
        
        info_text = (
            f'Objects: {len(objects)} | '
            f'Frame: #{self.detection_count} | '
            f'Published: {self.publish_count}'
        )
        cv2.putText(vis_image, info_text, (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 添加底部信息
        session_id = result_data.get('session_id', 'N/A')
        task_uuid = result_data.get('uuid', 'N/A')
        bottom_text = f'Session: {session_id[:16]}... | UUID: {task_uuid[:8]}... | Press ESC/Q to close'
        cv2.putText(vis_image, bottom_text, (10, h - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # 显示结果
        cv2.imshow('Grounding DINO Detection', vis_image)
        
        # 🆕 处理键盘事件
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q') or key == ord('Q'):  # ESC 或 Q 键
            self.get_logger().info('🔴 检测到关闭命令，禁用可视化...')
            self.set_parameters([rclpy.parameter.Parameter(
                'enable_visualization',
                rclpy.Parameter.Type.BOOL,
                False
            )])

def main(args=None):
    rclpy.init(args=args)
    node = GroundingDinoAsyncClient()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\n\n🛑 程序已停止')
        print(f'📊 最终统计: ')
        print(f'   - 总检测次数: {node.detection_count}')
        print(f'   - 成功: {node.success_count}')
        print(f'   - 失败: {node.failed_count}')
        print(f'   - 发布: {node.publish_count}')
        if node.detection_count > 0:
            success_rate = (node.success_count / node.detection_count) * 100
            print(f'   - 成功率: {success_rate:.1f}%')
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()