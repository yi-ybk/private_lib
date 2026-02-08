# ================= 库导入区 =================
# OpenCV：用于图像/视频的读取、预处理、绘制及保存
import cv2
# NumPy：用于数值计算和数组操作（模型输入输出处理核心）
import numpy as np
# RKNNLite：用于在瑞芯微嵌入式平台加载和运行RKNN模型
from rknnlite.api import RKNNLite
# argparse：用于解析命令行参数（指定模型/视频路径）
import argparse
# time：用于计算处理帧率（FPS）
import time
# BYTETracker：字节跳动开源的轻量级目标跟踪算法
from byte_tracker import BYTETracker


# ================= 全局配置区 =================
# 模型输入图像尺寸（YOLOv8默认640x640）
IMG_SIZE = (640, 640) 
# 检测类别（此处仅检测网球）
CLASSES = ("tennisBall",)
# DFL（Distribution Focal Loss）解码的最大通道数（YOLOv8默认16）
REG_MAX = 16 

# === ByteTrack跟踪器参数配置类 ===
class PredictorArgs:
    def __init__(self):
        self.track_thresh = 0.4    # 跟踪置信度阈值：检测框置信度>此值才参与跟踪
        self.track_buffer = 30     # 跟踪缓冲区：目标消失后保留ID的最大帧数（30帧≈1秒）
        self.match_thresh = 0.8    # 匹配阈值：前后帧目标的IOU匹配阈值（越高越严格）
        self.aspect_ratio_thresh = 1.6  # 宽高比阈值：过滤异常比例的检测框
        self.min_box_area = 10     # 最小框面积：过滤过小的检测框（避免噪声）
        self.mot20 = False         # 是否适配MOT20数据集（False则使用通用配置）

# ================= 工具函数区 =================

def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    """
    图像预处理:Letterbox操作(保持宽高比缩放+填充)
    目的:避免直接resize导致图像畸变,适配模型输入尺寸
    
    Args:
        im (np.ndarray): 原始图像(HWC格式,BGR通道)
        new_shape (tuple): 目标尺寸(w, h)
        color (tuple): 填充颜色(BGR,默认黑色)
    
    Returns:
        im (np.ndarray): 预处理后的图像
        (r, (dw, dh)): 缩放比例,x/y方向填充量
    """
    # 获取原始图像尺寸（高度、宽度）
    shape = im.shape[:2]
    # 若目标尺寸为int，则转为正方形
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    
    # 计算缩放比例（取宽/高缩放比例的最小值，避免溢出）
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    # 计算缩放后的实际尺寸（无填充）
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    # 计算需要填充的宽度和高度（左右/上下均分）
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2  # 左右各填充dw/2
    dh /= 2  # 上下各填充dh/2
    
    # 若原始尺寸≠缩放后尺寸，则进行resize
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    # 计算实际填充量（四舍五入避免像素偏差）
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    # 边界填充（BORDER_CONSTANT：固定颜色填充）
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, (r, (dw, dh))

def softmax(x, axis=-1):
    """
    Softmax激活函数:将DFL的输出转为概率分布
    
    Args:
        x (np.ndarray): 输入数组(DFL的原始输出)
        axis (int): 计算维度（默认最后一维）
    
    Returns:
        np.ndarray: Softmax归一化后的概率分布
    """
    # 数值稳定：减去最大值避免指数爆炸
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)
    # 归一化得到概率
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def dfl_decode(box_feat, anchors):
    """
    解码DFL(Distribution Focal Loss)输出:将分布特征转为实际坐标偏移量
    
    Args:
        box_feat (np.ndarray): DFL输出特征(shape=[N, 4*REG_MAX])
        anchors (None): 锚点框(YOLOv8无锚点,此处留空)
    
    Returns:
        np.ndarray: 解码后的坐标偏移量(shape=[N,4])
    """
    N, _ = box_feat.shape
    # 重塑为[N,4,REG_MAX]：4个坐标（l/t/r/b），每个对应REG_MAX个分布值
    box_feat = box_feat.reshape(N, 4, REG_MAX)
    # Softmax转为概率分布
    prob = softmax(box_feat, axis=2)
    # 加权求和：概率 × 位置索引（0~REG_MAX-1）→ 实际偏移量
    exp_val = np.sum(prob * np.arange(REG_MAX), axis=2)
    return exp_val

def post_process_3_outputs(outputs, conf_thres=0.4, iou_thres=0.45):
    """
    YOLOv8模型输出后处理:解析多尺度输出→筛选置信度→解码坐标→NMS去重
    
    Args:
        outputs (list): RKNN推理输出(包含3个尺度的特征图)
        conf_thres (float): 置信度阈值(过滤低置信度框)
        iou_thres (float): NMS的IOU阈值(合并重复框)
    
    Returns:
        np.ndarray: 最终检测框(xyxy格式,shape=[M,4])
        np.ndarray: 对应置信度(shape=[M,])
    """
    boxes_list = []  # 存储各尺度的检测框
    scores_list = [] # 存储各尺度的置信度

    # 遍历每个尺度的输出特征图
    for output in outputs:
        # YOLOv8输出格式：[batch, h, w, 4*REG_MAX + num_classes]
        # 若通道维度在最后，转为[batch, c, h, w]（适配处理逻辑）
        if output.shape[3] == (4 * REG_MAX + len(CLASSES)):
            output = output.transpose(0, 3, 1, 2)
        
        bs, c, h, w = output.shape  # bs=1（单张输入）
        stride = IMG_SIZE[0] / h    # 计算当前尺度的下采样步长（8/16/32）
        # 展平特征图：[c, h*w] → [h*w, c]（便于逐像素处理）
        output = output.reshape(c, -1).transpose()
        
        # 分离输出：前4*REG_MAX为坐标特征，后num_classes为类别得分
        box_feats = output[:, :4 * REG_MAX] 
        cls_scores = output[:, 4 * REG_MAX:]
        
        # Sigmoid激活：将类别得分转为0~1的置信度
        scores = 1 / (1 + np.exp(-cls_scores)) 
        # 取每个框的最大类别置信度（此处仅1类，即网球置信度）
        max_scores = np.max(scores, axis=1)
        
        # 筛选高置信度框：仅保留置信度>阈值的框
        mask = max_scores > conf_thres
        if not np.any(mask):
            continue  # 无有效框则跳过当前尺度
            
        # 提取有效框的特征和置信度
        valid_box_feats = box_feats[mask]
        valid_scores = max_scores[mask]
        
        # 生成网格坐标：对应特征图的每个像素位置（grid_x, grid_y）
        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        grid_x = grid_x.flatten()[mask]  # 有效框的x网格坐标
        grid_y = grid_y.flatten()[mask]  # 有效框的y网格坐标
        
        # 解码DFL输出：得到坐标偏移量（l/t/r/b）
        dist = dfl_decode(valid_box_feats, None)
        lt, rb = dist[:, :2], dist[:, 2:]  # lt=left/top偏移，rb=right/bottom偏移
        
        # 计算实际坐标（xyxy格式）：网格坐标 + 0.5（像素中心） ± 偏移量 → 乘以步长还原
        x1y1 = (np.stack([grid_x, grid_y], axis=1) + 0.5 - lt) * stride
        x2y2 = (np.stack([grid_x, grid_y], axis=1) + 0.5 + rb) * stride
        box_xyxy = np.concatenate((x1y1, x2y2), axis=1)  # 拼接为[x1,y1,x2,y2]
        
        # 添加到列表
        boxes_list.append(box_xyxy)
        scores_list.append(valid_scores)

    # 若无有效框，返回空数组
    if not boxes_list:
        return np.array([]), np.array([]) 

    # 合并所有尺度的框和置信度
    boxes = np.concatenate(boxes_list, axis=0)
    scores = np.concatenate(scores_list, axis=0)

    # 转换为NMS所需格式：[x1,y1,w,h]（OpenCV的NMS要求）
    boxes_nms = np.zeros_like(boxes)
    boxes_nms[:, 0] = boxes[:, 0]          # x1
    boxes_nms[:, 1] = boxes[:, 1]          # y1
    boxes_nms[:, 2] = boxes[:, 2] - boxes[:, 0]  # w = x2 - x1
    boxes_nms[:, 3] = boxes[:, 3] - boxes[:, 1]  # h = y2 - y1

    # 非极大值抑制（NMS）：去除重复框
    indices = cv2.dnn.NMSBoxes(boxes_nms.tolist(), scores.tolist(), conf_thres, iou_thres)

    final_boxes = []
    final_scores = []

    # 提取NMS后的结果
    if len(indices) > 0:
        indices = indices.flatten()  # 展平索引（适配OpenCV返回格式）
        final_boxes = boxes[indices]
        final_scores = scores[indices]
        # 调试信息：打印最终检测框数量和最大置信度
        print(f"DEBUG: Found {len(final_boxes)} boxes after NMS. Max Score: {np.max(final_scores):.4f}")

    return np.array(final_boxes), np.array(final_scores)

def draw_tracks(image, online_targets):
    """
    绘制跟踪结果:在图像上画出跟踪框,ID及置信度
    
    Args:
        image (np.ndarray): 原始图像(BGR格式)
        online_targets (list): ByteTrack输出的跟踪目标(包含tlwh,track_id,score)
    """
    for t in online_targets:
        tlwh = t.tlwh    # 跟踪框坐标（top-left-x, top-left-y, width, height）
        tid = t.track_id # 跟踪ID（唯一标识目标）
        score = t.score  # 跟踪框置信度
        
        # 转换为xyxy格式（便于绘制矩形）
        x1, y1, w, h = tlwh
        x2, y2 = x1 + w, y1 + h

        # 边界检查：避免坐标超出图像范围
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(image.shape[1], int(x2)), min(image.shape[0], int(y2))

        # 生成唯一颜色：根据ID分配颜色（避免不同目标颜色重复）
        color_id = int(tid * 123457 % 255)
        color = (color_id, 255 - color_id, (color_id + 50) % 255)

        # 绘制跟踪框（矩形）
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签（ID + 置信度）
        label = f"ID:{tid} {score:.2f}"
        cv2.putText(image, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# ================= 主程序入口 =================
if __name__ == '__main__':
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='RKNNLite YOLOv8 + ByteTrack 网球跟踪')
    parser.add_argument('--model_path', type=str, required=True, help='RKNN模型文件路径(.rknn)')
    parser.add_argument('--video_path', type=str, required=True, help='输入视频路径(支持mp4/avi等)')
    parser.add_argument('--save_path', type=str, default='./output_track.mp4', help='跟踪结果保存路径')
    args = parser.parse_args()

    # 1. 初始化RKNNLite(加载模型+运行时初始化)
    rknn = RKNNLite()
    # 加载RKNN模型文件
    if rknn.load_rknn(args.model_path) != 0:
        print("RKNN模型加载失败!请检查模型路径或文件完整性")
        exit(1)
    # 初始化RKNN运行时(适配硬件平台)
    if rknn.init_runtime() != 0:
        print("RKNN运行时初始化失败!请检查硬件环境")
        exit(1)

    # 2. 初始化ByteTrack跟踪器
    tracker_args = PredictorArgs()
    tracker = BYTETracker(tracker_args)
    print("ByteTrack跟踪器初始化成功!")

    # 3. 打开输入视频
    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened(): 
        print("视频打开失败!请检查路径或文件格式")
        exit(1)

    # 获取视频属性（用于保存输出视频）
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))   # 视频宽度
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) # 视频高度
    fps = cap.get(cv2.CAP_PROP_FPS)                       # 视频帧率
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')              # 视频编码格式（mp4）
    # 创建视频写入器（保存跟踪结果）
    out = cv2.VideoWriter(args.save_path, fourcc, fps, (frame_width, frame_height))

    frame_idx = 0  # 帧计数器
    # 逐帧处理视频
    while True:
        # 读取一帧图像
        ret, frame = cap.read()
        if not ret: break  # 视频读取完毕则退出循环
        t0 = time.time()   # 记录帧处理开始时间

        # 4. 图像预处理（Letterbox+通道转换）
        img, (ratio, dwdh) = letterbox(frame, new_shape=IMG_SIZE)  # Letterbox缩放+填充
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)             # BGR→RGB（模型输入要求）
        input_data = np.expand_dims(img_rgb, 0)                    # 添加batch维度（shape=[1,640,640,3]）

        # 5. RKNN模型推理（输入RGB图像，输出3个尺度特征图）
        outputs = rknn.inference(inputs=[input_data])

        # 6. 后处理（解析检测框）
        boxes, scores = post_process_3_outputs(outputs)

        # 7. 坐标映射：从模型输入尺寸（640x640）还原到原始图像尺寸
        detections = []
        if len(boxes) > 0:
            # 还原x坐标：减去填充量dw → 除以缩放比例ratio
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dwdh[0]) / ratio
            # 还原y坐标：减去填充量dh → 除以缩放比例ratio
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dwdh[1]) / ratio
            # 拼接为ByteTrack所需格式：[x1,y1,x2,y2,score]
            detections = np.hstack((boxes, scores[:, np.newaxis]))

        # 8. 更新ByteTrack跟踪器（输入检测框，输出跟踪结果）
        img_info = (frame.shape[0], frame.shape[1])  # 图像尺寸（h,w）
        img_size = (frame.shape[0], frame.shape[1])  # 图像尺寸（h,w）
        online_targets = tracker.update(detections, img_info, img_size)

        # 9. 绘制跟踪结果（框+ID+置信度）
        draw_tracks(frame, online_targets)

        # 计算并绘制FPS（每秒处理帧数）
        process_fps = 1.0 / (time.time() - t0)
        cv2.putText(frame, f"FPS: {process_fps:.1f}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 保存当前帧到输出视频
        out.write(frame)
        
        # 每30帧打印一次进度
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"已处理帧：{frame_idx} | 当前FPS:{process_fps:.1f}")

    # 资源释放（避免内存泄漏）
    cap.release()       # 释放视频捕获对象
    out.release()       # 释放视频写入对象
    rknn.release()      # 释放RKNN运行时资源
    print(f"跟踪完成！结果已保存至：{args.save_path}")