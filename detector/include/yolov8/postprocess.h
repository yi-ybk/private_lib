#ifndef _RKNN_YOLOV8_DEMO_POSTPROCESS_H_
#define _RKNN_YOLOV8_DEMO_POSTPROCESS_H_

#include <stdint.h>
#include <vector>
#include <string>
#include "rknn_api.h"
#include "common.h"
#include "image_utils.h"

#define REG_MAX 16   //最大回归范围，设置为 16 适配模型转换脚本
#define OBJ_NAME_MAX_SIZE 64
#define OBJ_NUMB_MAX_SIZE 128   // 单张图片最大支持的检测目标数
#define DEFAULT_NMS_THRESH 0.45    // NMS 阈值，即去除重叠框的阈值
#define DEFAULT_BOX_THRESH 0.25    // 置信度阈值

// class rknn_app_context_t;

typedef struct {
    image_rect_t box;
    float prop;
    int cls_id;
} object_detect_result;

typedef struct {
    int id;
    int count;
    object_detect_result results[OBJ_NUMB_MAX_SIZE];
} object_detect_result_list;

int init_post_process(const char* label_path);
void deinit_post_process();
const char *class_cls_to_name(int cls_id);
int post_process(rknn_app_context_t *app_ctx, void *outputs, letterbox_t *letter_box, float conf_threshold, float nms_threshold, object_detect_result_list *od_results);

void deinitPostProcess();

extern std::vector<std::string> labels;

#endif //_RKNN_YOLOV8_DEMO_POSTPROCESS_H_
