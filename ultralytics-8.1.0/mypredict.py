import cv2
from ultralytics import YOLO
import time

# ================= 配置区域 =================
# 1. 模型路径 (直接用训练出来的 .pt 文件，不需要转 rknn)
MODEL_PATH = "runs/detect/tennisBall/weights/best.pt" 

# 2. 视频源 (填 '0' 使用摄像头，或者填视频文件路径)
VIDEO_PATH = "tennis.mp4" 
# VIDEO_PATH = 0  # 如果要测试电脑摄像头，解开这行

# 3. 保存路径
SAVE_PATH = "pc_result.mp4"

# 4. 置信度阈值
CONF_THRES = 0.25
# ===========================================

def main():
    # --- 1. 加载模型 ---
    print(f"正在加载模型: {MODEL_PATH} ...")
    # 电脑端会自动识别是否有显卡，有显卡就会用 GPU
    model = YOLO(MODEL_PATH)

    # --- 2. 打开视频源 ---
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"错误: 无法打开视频 {VIDEO_PATH}")
        return

    # 获取视频属性，用于保存
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频信息: {w}x{h} @ {fps:.2f} FPS")

    # --- 3. 初始化视频写入器 ---
    # Windows/Linux 下通常使用 mp4v 编码
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(SAVE_PATH, fourcc, fps, (w, h))

    print("开始推理 (按 'q' 键退出)...")
    
    frame_idx = 0
    start_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            break # 视频结束

        # --- 4. 核心推理 (一行代码搞定) ---
        # device=0 表示使用第一张显卡 (RTX 4060)
        # stream=True 表示流媒体模式，内存占用更低
        results = model(frame, conf=CONF_THRES, device=0, verbose=False)

        # --- 5. 绘制结果 ---
        # ultralytics 自带了 plot() 函数，非常方便，不需要自己写 draw
        annotated_frame = results[0].plot()

        # --- 6. 显示与保存 ---
        # 实时显示画面
        cv2.imshow("YOLOv8 PC Inference", annotated_frame)
        
        # 写入视频文件
        out.write(annotated_frame)

        # 计算并打印 FPS
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"正在处理帧: {frame_idx}/{total_frames}")

        # 按 Q 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    end_time = time.time()
    duration = end_time - start_time
    avg_fps = frame_idx / duration
    print(f"\n处理完成!")
    print(f"总耗时: {duration:.2f}s")
    print(f"平均 FPS: {avg_fps:.2f}")
    print(f"结果已保存至: {SAVE_PATH}")

if __name__ == "__main__":
    main()