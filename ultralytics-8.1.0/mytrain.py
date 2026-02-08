# 注释用中文写
from ultralytics import YOLO
import cv2

if __name__ == "__main__":
    # 加载预训练的YOLOv8模型
    model = YOLO("yolov8n.pt")  # 使用YOLOv8n预训练模型

    # 训练模型
    model.train(
        data="./datasets/tennisBall/tennisBall.yaml",  # 数据集配置文件
        epochs=70,        # 训练轮数
        imgsz=640,        # 输入图像尺寸
        batch=8,          # 批量大小
        name="test",       # 训练结果保存的目录名称 
        exist_ok=True,     # 如果结果目录已存在则覆盖
        cache=False,   # 不使用缓存加速训练
    )
