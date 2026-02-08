from ultralytics import YOLO
from rknn.api import RKNN
import numpy as np
import cv2

if __name__ == "__main__":
    # 模型路径
    pt_model_path = "runs/detect/tennisBall/weights/best.pt"
    onnx_model_path = "runs/detect/tennisBall/weights/best2.onnx"
    rknn_model_path = "tennisBall.rknn"
    target_platform = "rk3566"  # 目标平台

    # 加载预训练的YOLOv8模型
    model = YOLO(pt_model_path)  # 使用YOLOv8n预训练模型
    # 导出模型为ONNX格式
    print(f"正在导出ONNX模型到 {onnx_model_path} ...")
    model.export(format="onnx",
                 opset=12,
                 simplify=True
                )  # 导出为ONNX格式
    print("ONNX模型导出成功。")

    # # 创建RKNN对象
    # rknn = RKNN()
    # print("正在配置RKNN模型...")
    # # 配置RKNN模型
    # rknn.config(
    #     target_platform=target_platform,
    #     mean_values=[[0, 0, 0]],
    #     std_values=[[255, 255, 255]],
    # )

    # print("正在加载ONNX模型...")
    # # 加载ONNX模型
    # ret = rknn.load_onnx(model=onnx_model_path)
    # if ret != 0:
    #     print("加载ONNX模型失败!")
    #     exit(ret)

    # print("正在构建RKNN模型...")
    # # 构建RKNN模型
    # ret = rknn.build(do_quantization=False)
    # if ret != 0:
    #     print("构建RKNN模型失败!")
    #     exit(ret)

    # # 导出RKNN模型
    # print(f"正在导出RKNN模型到 {rknn_model_path} ...")
    # ret = rknn.export_rknn(rknn_model_path)
    # if ret != 0:
    #     print("导出RKNN模型失败!")
    #     exit(ret)

    # print("RKNN模型已成功导出为rknn格式。")

    # rknn.release()        

