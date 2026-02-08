import cv2
import numpy as np
from rknnlite.api import RKNNLite
import argparse
import os

# 定义类别名称（因为你只训练了网球，所以这里只有一个）
CLASSES = ("tennisBall",)

def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    """
    图像预处理函数：将任意尺寸图片缩放+填充到 640x640，保持长宽比不变。
    """
    shape = im.shape[:2]  # 当前图片尺寸 [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # 1. 计算缩放比例 r
    # 取宽和高中缩放比例较小的那个，保证图片能完整塞进 640x640
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    
    # 2. 计算缩放后的新尺寸 (unpad)
    # round 四舍五入，确保像素点是整数
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    
    # 3. 计算需要填充的黑边大小 (dw, dh)
    # 总填充量 = 目标尺寸 - 缩放后尺寸
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

    # 4. 将填充量平均分配到两边 (Center Crop 的逆过程)
    dw /= 2  
    dh /= 2

    # 5. 执行缩放 (如果尺寸有变化)
    if shape[::-1] != new_unpad:  # shape[::-1] 是 (width, height)
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    
    # 6. 计算上下左右填充的具体像素数 (防止奇数除以2有小数)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    # 7. 给图片加黑边 (Border)
    # 这一步完成后，im 变成了标准的 640x640
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    
    # 返回处理后的图片，以及缩放比例和黑边大小（用于后续还原坐标）
    return im, (r, (dw, dh))

def post_process(outputs, img_h, img_w, conf_thres=0.25, iou_thres=0.45):
    """
    后处理函数：从 NPU 输出的乱码中提取真实的网球坐标。
    针对 RK3566 进行了极速优化。
    """
    # 1. 数据降维
    # outputs[0] 是 NPU 的原始输出，形状 (1, 5, 8400)
    # squeeze 后变成 (5, 8400) -> [cx, cy, w, h, score] x 8400个网格
    output = outputs[0].squeeze(0)
    
    # 2. 【极速过滤 - 第一步】提取置信度
    # 直接读取第 5 行 (索引4)，不做任何多余计算
    scores = output[4, :] 
    
    # 3. 生成掩码 (Mask)
    # 找出所有置信度 > 0.25 的索引，得到一个布尔数组
    mask = scores > conf_thres

    # 4. 【极速退出】如果没有检测到任何物体，直接返回空
    # 这一步能节省大量 CPU 时间
    if not np.any(mask):
        return []

    # 5. 【核心优化】应用掩码过滤
    # 从 8400 个框中，只保留 Mask 为 True 的那几十个框
    # 此时 output 形状变为 (5, N)，N 是剩下的框数量
    output = output[:, mask]
    scores = scores[mask]
    
    # 6. 【维度转置】
    # 只有在数据量减少后才转置，效率最高
    # (5, N) -> (N, 5)，每一行代表一个框
    output = output.transpose()

    # 7. 解析坐标
    # 取前 4 列：中心X, 中心Y, 宽, 高
    boxes = output[:, :4]
    
    # 8. 坐标格式转换 (cxcywh -> xywh 左上角)
    # 这一步是为了适配 cv2.dnn.NMSBoxes 的输入要求
    boxes_nms = np.copy(boxes)
    boxes_nms[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # 左上角 x = 中心x - 宽/2
    boxes_nms[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # 左上角 y = 中心y - 高/2
    # 宽和高保持不变，直接复用
    
    # 9. 执行 NMS (非极大值抑制)
    # 去除重叠度过高（IoU > 0.45）的框，保留分最高的那个
    # indices 是留下的框在数组中的索引
    indices = cv2.dnn.NMSBoxes(boxes_nms.tolist(), scores.tolist(), conf_thres, iou_thres)
    
    results = []
    if len(indices) > 0:
        indices = indices.flatten()
        for i in indices:
            # 10. 最终结果封装
            # 还原成 [x1, y1, x2, y2] (左上角, 右下角) 方便画图
            x1 = boxes_nms[i, 0]
            y1 = boxes_nms[i, 1]
            w = boxes_nms[i, 2]
            h = boxes_nms[i, 3]
            
            results.append({
                "class_id": 0, # 固定为0 (网球)
                "score": scores[i],
                "box": [x1, y1, x1 + w, y1 + h] # 输出 xyxy 格式
            })
    return results

def draw(image, results, ratio, dwdh):
    """
    画图函数：将检测框画在原图上。
    关键步骤：将 640x640 里的坐标还原回原图尺寸。
    """
    for res in results:
        box = res['box']
        score = res['score']
        class_id = res['class_id']
        
        # 1. 坐标还原 (逆运算)
        # 原图坐标 = (模型坐标 - 黑边偏移) / 缩放比例
        x1 = (box[0] - dwdh[0]) / ratio
        y1 = (box[1] - dwdh[1]) / ratio
        x2 = (box[2] - dwdh[0]) / ratio
        y2 = (box[3] - dwdh[1]) / ratio
        
        # 2. 边界限制 (防止画到图片外面报错)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        # 3. 画矩形框
        p1 = (int(x1), int(y1))
        p2 = (int(x2), int(y2))
        cv2.rectangle(image, p1, p2, (0, 255, 0), 2) # 绿色框
        
        # 4. 写文字标签
        label = f"{CLASSES[class_id]}: {score:.2f}"
        cv2.putText(image, label, (p1[0], p1[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        print(f"Detected: {label} at {p1}-{p2}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='RKNN模型路径')
    parser.add_argument('--img_path', type=str, required=True, help='测试图片路径')
    parser.add_argument('--save_path', type=str, default='./result.jpg', help='保存路径')
    args = parser.parse_args()

    # 1. 初始化 RKNN
    rknn = RKNNLite()
    print("--> Load RKNN model")
    ret = rknn.load_rknn(args.model_path)
    if ret != 0:
        print("Load failed!")
        exit(ret)
        
    print("--> Init runtime")
    # RK3566/3588 在板端运行时不需要指定 core_mask
    ret = rknn.init_runtime()
    if ret != 0:
        print("Init runtime failed!")
        exit(ret)

    # 2. 读取图片
    img_src = cv2.imread(args.img_path)
    if img_src is None:
        print(f"Cannot read image: {args.img_path}")
        exit()
        
    # 3. 预处理 (Letterbox)
    # img: 640x640 的数据
    # ratio, dwdh: 用于后续还原坐标的参数
    img, (ratio, dwdh) = letterbox(img_src)
    
    # 4. 增加 Batch 维度
    # RKNN 需要输入的形状是 (1, 640, 640, 3)
    input_data = np.expand_dims(img, 0)

    # 5. 推理 (NPU 工作)
    print("--> Running inference")
    outputs = rknn.inference(inputs=[input_data])
    
    # 6. 后处理 (CPU 工作)
    # 解析出网球在 640x640 图片中的坐标
    results = post_process(outputs, img_src.shape[0], img_src.shape[1])
    
    # 7. 画图保存
    if results:
        # 在 draw 函数里会将坐标还原回原图尺寸
        draw(img_src, results, ratio, dwdh)
        cv2.imwrite(args.save_path, img_src)
        print(f"Done! Result saved to {args.save_path}")
    else:
        print("No object detected.")

    rknn.release()