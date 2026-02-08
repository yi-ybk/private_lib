import torch
from ultralytics import YOLO
from rknn.api import RKNN
import os

# ================= 定义解耦头的逻辑 (重要) =================
def new_forward(self, x):
    res = []
    for i in range(self.nl):
        bboxes = self.cv2[i](x[i])
        scores = self.cv3[i](x[i])
        # 输出 [Batch, 64 + nc, H, W]
        res.append(torch.cat((bboxes, scores), 1))
    return res

if __name__ == "__main__":
    # ----------------配置----------------
    pt_model_path = "runs/detect/test/weights/best.pt"   # 输入 PT 模型路径
    onnx_model_path = "runs/detect/test/weights/best_headless.onnx"  # 输出 Headless ONNX 路径
    rknn_model_path = "test_int8.rknn"    # 输出 RKNN 模型路径
    target_platform = "rk3566"  # 部署目标平台
    dataset_path = "./quant_data/tennisBall/dataset.txt"  # 量化数据集文件，内容为量化图片的路径

    # ---------------- 导出 Headless ONNX ----------------
    if not os.path.exists(onnx_model_path):
        print(">>> 正在加载 PT 并应用 Monkey Patch...")
        model = YOLO(pt_model_path)
        
        # 替换检测头，剥离后处理
        detect_layer = model.model.model[-1]
        detect_layer.forward = type(detect_layer.forward)(new_forward, detect_layer)
        
        print(">>> 导出 Headless ONNX...")
        # 必须指定 imgsz，RKNN 不建议使用动态输入
        model.export(format="onnx", opset=12, simplify=True, imgsz=[640, 640])
        # 注意：ultralytics 默认导出名可能不带 _headless，这里确保路径一致
        os.rename(pt_model_path.replace(".pt", ".onnx"), onnx_model_path)
    
    # ---------------- 转换为 RKNN ----------------
    rknn = RKNN(verbose=False)
    print(f">>> 配置 RKNN ({target_platform})...")
    
    # YOLOv8/v11 归一化参数：(0-255) -> (0-1) 对应 mean=[0,0,0], std=[255,255,255]
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=target_platform,
        quantized_dtype='asymmetric_quantized-8',
        optimization_level=3
    )

    print(">>> 加载 ONNX...")
    ret = rknn.load_onnx(model=onnx_model_path)
    if ret != 0:
        print("加载失败！")
        exit(ret)

    print(">>> 构建 INT8 模型 (量化中)...")
    # dataset 指定校准图片，通常放 20-100 张代表性的训练集图片
    ret = rknn.build(do_quantization=True, dataset=dataset_path)
    if ret != 0:
        print("构建失败！")
        exit(ret)

    print(f">>> 导出 RKNN: {rknn_model_path}")
    ret = rknn.export_rknn(rknn_model_path)
    if ret != 0:
        print("导出失败！")
        exit(ret)

    print("\n✅ 转换成功！")
    rknn.release()