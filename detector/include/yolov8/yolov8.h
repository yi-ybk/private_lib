#ifndef _YOLOV8_H_
#define _YOLOV8_H_

#include <ros/ros.h>
#include "yolov8/rknn_api.h"
#include "yolov8/common.h"
#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgcodecs/imgcodecs.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>

#define ZERO_COPY 1

// 定义内存池大小，必须 >= ThreadSafeQueue_Length_Max 的最大长度
#define MEM_POOL_SIZE 4 
#define ThreadSafeQueue_Length_Max 4

#if defined(RV1106_1103) 
    typedef struct {
        char *dma_buf_virt_addr;
        int dma_buf_fd;
        int size;
    }rknn_dma_buf;
#endif

typedef struct {
    rknn_context rknn_ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs;
    rknn_tensor_attr* output_attrs;
#if defined(RV1106_1103) 
    rknn_tensor_mem* input_mems[1];
    rknn_tensor_mem* output_mems[9];
    rknn_dma_buf img_dma_buf;
#endif
#if defined(ZERO_COPY)  
    rknn_tensor_mem* input_mems[MEM_POOL_SIZE][1];
    rknn_tensor_mem* output_mems[MEM_POOL_SIZE][9];
    rknn_tensor_attr* input_native_attrs; // 原生属性只存一份即可
    rknn_tensor_attr* output_native_attrs;
#endif
    int model_channel;
    int model_width;
    int model_height;
    bool is_quant;

    bool is_async;
    bool is_zero_copy;
    int pool_size;   // Create Input Memory Pool, 同步只申请1个，异步申请池大小
} rknn_app_context_t;

#include "postprocess.h"

class FrameData{
    public:
        int frame_id;
        cv::Mat ori_img;  // 原始图像
        image_buffer_t preprocess_img;  // 预处理后的图像缓冲区（送入NPU）
        letterbox_t letter_box;  // 缩放参数

        int mem_slot_index; // 记录当前帧使用的是内存池中的哪个槽位
        // NPU 输出结果的临时缓存 (用于从 NPU 内存拷出并转正格式给 CPU 后处理)
        void* output_bufs[9]; 
        rknn_output outputs[9];  // NPU 原始输出结果(兼容旧接口)

        object_detect_result_list results; // 检测结果列表
        bool is_last = false;

        FrameData() {
            memset(output_bufs, 0, sizeof(output_bufs)); // 初始化为空指针, 防止 free 时崩溃
        }
        ~FrameData() {
            // 析构时释放临时转存的输出 buffer
            for(int i=0; i<9; i++) {
                if(output_bufs[i]) free(output_bufs[i]);
            }
        }
};

template <typename T>
class ThreadSafeQueue {
    public:
        void push(T val){
            std::unique_lock<std::mutex> lock(mutex);
            while (queue.size() >= max_size) {
                // 如果队列已满，等待直到有空间
                cond_var.wait(lock); //临时释放锁
            }
            queue.push(val);
            cond_var.notify_one();
        }

        T pop(){
            std::unique_lock<std::mutex> lock(mutex);
            while(queue.empty()){
                cond_var.wait(lock); //临时释放锁
            }
            T val = queue.front();
            queue.pop();
            cond_var.notify_one();
            return val;
        }

    private:
        std::queue<T> queue;
        std::mutex mutex;
        std:: condition_variable cond_var;
        size_t max_size = ThreadSafeQueue_Length_Max;
};

template class ThreadSafeQueue<FrameData*>;
template class ThreadSafeQueue<int>;

int init_yolov8_model(const char *model_path, rknn_app_context_t *app_ctx);
int init_yolov8_model_zero_copy(const char *model_path, rknn_app_context_t *app_ctx);
int release_yolov8_model(rknn_app_context_t *app_ctx);
int inference_yolov8_model(rknn_app_context_t *app_ctx, 
                                   image_buffer_t *img, 
                                   object_detect_result_list *od_results,
                                   const float conf_threshold, 
                                   const float nms_threshold);
int preprocess(FrameData* frame_data, cv::Mat& origin_frame, rknn_app_context_t *app_ctx);
int NC1HWC2_i8_to_NCHW_i8(const int8_t *src, int8_t *dst, int *dims, int channel, int h, int w, int zp, float scale);

#endif