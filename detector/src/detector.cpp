#include <ros/ros.h>
#include "yolov8/yolov8.h"
#include "yolov8/image_utils.h"
#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgcodecs/imgcodecs.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <chrono>
#include <image_transport/image_transport.h>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <algorithm> 
#include <cctype> 

class DetectorNode {
    public:
        DetectorNode(std::string model_path,std::string labels_path,std::string video_path,std::string output_path,
                     bool is_async, bool is_save_video, bool is_zero_copy,
                     float conf_threshold,float nms_threshold,ros::NodeHandle& nh):
                    model_path(model_path),labels_path(labels_path),video_path(video_path),output_path(output_path),is_save_video(is_save_video),
                    conf_threshold(conf_threshold),nms_threshold(nms_threshold),nh(nh)
        {
            // 初始化后处理标签
            if (init_post_process(this->labels_path.c_str()) != 0) {
                ROS_ERROR("加载标签文件失败: %s", labels_path.c_str());
                ros::shutdown();
            }

            memset(&app_ctx, 0, sizeof(rknn_app_context_t));
            app_ctx.is_zero_copy = is_zero_copy;
            app_ctx.is_async = is_async;
            if(app_ctx.is_zero_copy == true){
                if (init_yolov8_model_zero_copy(model_path.c_str(), &(this->app_ctx)) != 0) {
                    ROS_ERROR("模型初始化失败!");
                }
            }
            else{
                if (init_yolov8_model(model_path.c_str(), &(this->app_ctx)) != 0) {
                    ROS_ERROR("模型初始化失败!");
                }
            }

            // 初始化空闲槽位队列
            if (app_ctx.is_zero_copy == true) { // 假设你有这个标志
                int init_pool_size = is_async ? MEM_POOL_SIZE : 1;
                for (int i = 0; i < init_pool_size; i++) {
                    free_slot_queue.push(i);
                }
            }
            ROS_INFO("模型初始化成功!");

            bool is_camera_index = false;
            int cam_id = -1;

            // 逻辑 A：判断是否为纯数字 (如 "0", "11")
            // 检查是否为纯数字 (且不为空)
            bool is_pure_digits = std::all_of(video_path.begin(), video_path.end(), [](unsigned char c) {
                return std::isdigit(c);
            });

            // 检查是否为 /dev/videoX 格式
            bool is_dev_path = (video_path.find("/dev/video") == 0);

            try {
                if (is_pure_digits && !video_path.empty()) {
                    is_camera_index = true;
                    cam_id = std::stoi(video_path);
                } else if (is_dev_path && video_path.length() > 10) {
                    is_camera_index = true;
                    std::string id_str = video_path.substr(10); // 提取 "/dev/video" 之后的部分
                    cam_id = std::stoi(id_str);
                }
            } catch (const std::exception& e) {
                ROS_ERROR("解析 video_path (%s) 失败: %s", video_path.c_str(), e.what());
                is_camera_index = false; // 发生解析异常，回退到文件模式
            }

            // 打开摄像头或视频文件
            if (is_camera_index) {
                ROS_INFO("尝试打开 USB 摄像头，设备索引: %d", cam_id);
                cap.open(cam_id, cv::CAP_V4L2);
                
                // 建议：对于 USB 摄像头，通常需要手动设置分辨率和格式以获得高帧率
                // cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
                // cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
                cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            } else {
                ROS_INFO("尝试打开视频文件: %s", video_path.c_str());
                cap.open(video_path);
            }

            if (!cap.isOpened()) {
                ROS_ERROR("无法打开视频文件: %s", this->video_path.size() ? this->video_path.c_str() : "空路径");
                ros::shutdown();
            }

            // 初始化视频保存器 (cv::VideoWriter)
            int frame_width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
            int frame_height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);

            video_fps = cap.get(cv::CAP_PROP_FPS);
            if (video_fps <= 0){
                video_fps = 30.0; // 防止获取失败
            } 

            // 使用 MP4V 编码保存为 .mp4 格式
            writer.open(this->output_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 
                        video_fps, cv::Size(frame_width, frame_height));

            if (!writer.isOpened()) {
                ROS_ERROR("无法创建视频保存文件: %s", this->output_path.c_str());
                ros::shutdown();
            }

            ROS_INFO("检测节点初始化成功，开始处理视频...");
        }

        int runs_Synchronous() {
            FrameData* frame_data = new FrameData();
            // 同步模式下，如果开启了零拷贝，依然从空闲队列拿槽位（池大小通常为1）
            int slot = -1;

            ros::Rate rate(video_fps); // 匹配视频帧率
  	        while (ros::ok()) {
                // 记录开始时间
                int64_t now_tick = cv::getTickCount();
                if (last_tick != 0) {
                    // 计算当前循环与上一次循环之间的时间间隔
                    double interval = (double)(now_tick - last_tick) / cv::getTickFrequency();
                    double instant_fps = 1.0 / interval;

                    // 指数移动平均滤波，让数值显示更稳定
                    if (current_fps == 0) current_fps = instant_fps;
                    else current_fps = current_fps * 0.9 + instant_fps * 0.1;
                }
                last_tick = now_tick;

                cap >> frame_data->ori_img;
                if (frame_data->ori_img.empty()) {
                    ROS_INFO("视频播放完毕或读取失败。");
                    break;
                }

                // 获取槽位 (仅零拷贝模式)
                if (app_ctx.is_zero_copy == true) {
                    slot = free_slot_queue.pop(); // 获取唯一的可用槽位 (索引通常为0)
                    frame_data->mem_slot_index = slot;
                }

                // 预处理 (根据 is_zero_copy 决定是 new 内存还是写 NPU 显存)
                if (preprocess(frame_data, frame_data->ori_img, &(this->app_ctx)) != 0) {
                    ROS_WARN("预处理失败");
                    if (app_ctx.is_zero_copy) free_slot_queue.push(slot);
                    else delete[] frame_data->preprocess_img.virt_addr;
                    continue;
                }

                // 推理阶段
                int ret = -1;
                if (app_ctx.is_zero_copy == true) {
                    // --- 零拷贝推理路径 ---
                    ret = rknn_set_io_mem(app_ctx.rknn_ctx, app_ctx.input_mems[slot][0], &app_ctx.input_native_attrs[0]);
                    if (ret == 0) {
                        ret = rknn_run(app_ctx.rknn_ctx, nullptr);
                    }
                } else {
                    // --- 普通推理路径 ---
                    rknn_input inputs[1];
                    memset(inputs, 0, sizeof(inputs));
                    inputs[0].index = 0;
                    inputs[0].type = RKNN_TENSOR_UINT8;
                    inputs[0].fmt = RKNN_TENSOR_NHWC;
                    inputs[0].size = app_ctx.model_width * app_ctx.model_height * app_ctx.model_channel;
                    inputs[0].buf = frame_data->preprocess_img.virt_addr;

                    ret = rknn_inputs_set(app_ctx.rknn_ctx, app_ctx.io_num.n_input, inputs);
                    if (ret == 0) {
                        ret = rknn_run(app_ctx.rknn_ctx, nullptr);
                    }
                }

                // 获取输出并后处理
                if (ret == 0) {
                    memset(frame_data->outputs, 0, sizeof(frame_data->outputs));
                    for (int i = 0; i < app_ctx.io_num.n_output; i++) {
                        frame_data->outputs[i].index = i;
                        frame_data->outputs[i].want_float = (!app_ctx.is_quant);
                    }
                    // 获取结果
                    ret = rknn_outputs_get(app_ctx.rknn_ctx, app_ctx.io_num.n_output, frame_data->outputs, nullptr);

                    if (ret == 0) {
                        // 后处理 (NMS等)
                        post_process(&(this->app_ctx), frame_data->outputs, &(frame_data->letter_box),
                                     this->conf_threshold, this->nms_threshold, &(frame_data->results));

                        draw_results(frame_data->ori_img, frame_data->results, current_fps);
                        print_results(frame_data->results);

                        // 释放 outputs 内存 (必须调用)
                        rknn_outputs_release(app_ctx.rknn_ctx, app_ctx.io_num.n_output, frame_data->outputs);
                    }
                }                

                // 写入视频文件
                if(is_save_video && writer.isOpened()){
                    writer.write(frame_data->ori_img);
                }

                // 清理与回收
                if (app_ctx.is_zero_copy == true) {
                    free_slot_queue.push(slot); // 归还槽位
                } else {
                    if (frame_data->preprocess_img.virt_addr != nullptr) {
                        delete[] frame_data->preprocess_img.virt_addr;
                    }
                }
                
                ros::spinOnce();
    	        // rate.sleep();
  	        }

            delete frame_data;
            release_yolov8_model(&(this->app_ctx));

            return 0;
        }

        int runs_Asynchronous() {
            last_tick = 0;
            ThreadSafeQueue<FrameData*> input_queue;  // 采集 -> 推理
            ThreadSafeQueue<FrameData*> output_queue; // 推理 -> 后处理

            // 启动线程
            std::thread t1(&DetectorNode::Capture_Thread_Func, this, std::ref(input_queue));
            std::thread t2(&DetectorNode::Inference_Thread_Func, this, std::ref(input_queue), std::ref(output_queue));
            std::thread t3(&DetectorNode::Postprocess_Thread_Func, this, std::ref(output_queue));

            // 等待线程结束
            t1.join();
            t2.join();
            t3.join();

            release_yolov8_model(&(this->app_ctx));

            return 0;
        }

    private:
        ros::NodeHandle nh;
        cv::VideoCapture cap;
        cv::VideoWriter writer;
        std::string video_path;
        std::string model_path;
        std::string labels_path;
        std::string output_path;
        bool is_save_video;
        rknn_app_context_t app_ctx;
        float conf_threshold;
        float nms_threshold;
        double video_fps;
        int64_t last_tick = 0; // 记录上一帧处理完成的时间
        double current_fps = 0.0;   // 缓存计算出的 FPS
        ThreadSafeQueue<int> free_slot_queue; // 管理空闲的 NPU 内存槽位
        
        // 捕获线程与预处理函数
        void Capture_Thread_Func(ThreadSafeQueue<FrameData*>& input) {
            int frame_id = 0;
            while(ros::ok()){
                // 获取槽位：如果是零拷贝模式，必须等待有空闲槽位
                int slot = -1;
                if(app_ctx.is_zero_copy) {
                    // pop() 会阻塞，直到 Postprocess 线程归还槽位
                    // 彻底解决了 NPU 读写冲突的问题
                    slot = free_slot_queue.pop(); 
                }
                // ROS_INFO("Capture got slot: %d", slot);

                FrameData* frame_data = new FrameData();

                bool read_success = cap.read(frame_data->ori_img);
                if(!read_success || frame_data->ori_img.empty()){
                    if(!read_success) ROS_INFO("视频播放完毕。");
                    else ROS_WARN("读取到空帧 (Empty Frame)，结束采集。");
                    delete frame_data;
                    // 如果读取失败，把申请到的槽位还回去，否则程序会死锁
                    if(slot != -1) free_slot_queue.push(slot); 
                    break;
                }

                frame_data->frame_id = frame_id;
                frame_data->mem_slot_index = slot; // 赋值槽位
                
                frame_id++;

                if(preprocess(frame_data, frame_data->ori_img, &(this->app_ctx)) != 0){
                    ROS_WARN("帧 %d 预处理失败，跳过该帧。", frame_data->frame_id);
                    if(app_ctx.is_zero_copy == false){
                        delete[] frame_data->preprocess_img.virt_addr;  // 只有非零拷贝模式下，virt_addr 才是 new 出来的，才需要 delete[]
                    }
                    else{
                        free_slot_queue.push(slot); // 归还槽位
                    }
                    delete frame_data;
                    continue;
                }

                input.push(frame_data);
            }

            // 推送结束信号
            FrameData* end_node = new FrameData();
            end_node->is_last = true;
            input.push(end_node);
        }

        // NPU推理线程
        void Inference_Thread_Func(ThreadSafeQueue<FrameData*>& input, ThreadSafeQueue<FrameData*>& output){
            int ret;
            rknn_input inputs[1];
            memset(inputs, 0, sizeof(inputs));
            // Set Input Data
            inputs[0].index = 0;
            inputs[0].type = RKNN_TENSOR_UINT8;
            inputs[0].fmt = RKNN_TENSOR_NHWC;
            inputs[0].size = app_ctx.model_width * app_ctx.model_height * app_ctx.model_channel;
            
            while(ros::ok()){
                FrameData* frame_data = input.pop();
                if(frame_data->is_last == true){
                    output.push(frame_data);
                    break;
                }

                // 获取槽位
                int slot = frame_data->mem_slot_index;
                bool prepare_success = true; // 用于控制流程的标志位
                // ROS_INFO("Inference got slot: %d", slot);

                if(app_ctx.is_zero_copy == false){
                    inputs[0].buf = frame_data->preprocess_img.virt_addr;  //告诉 NPU “用哪块内存的数据作为输入”
                    ret = rknn_inputs_set(app_ctx.rknn_ctx, app_ctx.io_num.n_input, inputs);
                    if (ret < 0)
                    {
                        ROS_ERROR("rknn_input_set fail! ret=%d\n", ret);
                        prepare_success = false;
                    }
                }
                else{
                    // 零拷贝模式
                    // 动态绑定输入内存 (Input Zero-Copy)
                    ret = rknn_set_io_mem(app_ctx.rknn_ctx, app_ctx.input_mems[slot][0], &app_ctx.input_native_attrs[0]);
                    if (ret < 0) { 
                        ROS_ERROR("set input mem fail");
                        prepare_success = false;
                    }

                    // // 动态绑定输出内存 (Output Zero-Copy)
                    // if(prepare_success == true){
                    //     for (int i = 0; i < app_ctx.io_num.n_output; ++i) {
                    //         ret = rknn_set_io_mem(app_ctx.rknn_ctx, app_ctx.output_mems[slot][i], &app_ctx.output_native_attrs[i]);
                    //         if (ret < 0) {
                    //             ROS_ERROR("set output mem fail");
                    //             prepare_success = false;
                    //             break; // 跳出 for 循环，配合外面的 check 跳出本次 while 迭代
                    //         }
                    //     }
                    // }
                }

                // 统一错误处理：如果准备阶段失败，释放资源并跳过
                if (!prepare_success) {
                    if(app_ctx.is_zero_copy == false){
                        delete[] frame_data->preprocess_img.virt_addr;
                    }
                    else{
                        free_slot_queue.push(slot); // 归还槽位
                    }
                    delete frame_data;
                    continue;
                }

                // Run
                ret = rknn_run(app_ctx.rknn_ctx, nullptr);
                if (ret < 0)
                {
                    ROS_ERROR("rknn_run fail! ret=%d\n", ret);
                    if(app_ctx.is_zero_copy == false){
                        delete[] frame_data->preprocess_img.virt_addr;  // 只有非零拷贝模式下，virt_addr 才是 new 出来的，才需要 delete[]
                    }
                    else{
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        free_slot_queue.push(slot); // 归还槽位
                    }
                    delete frame_data;
                    continue;
                }

                // Get Output
                bool post_prepare_success = true;

                // if(app_ctx.is_zero_copy == false){
                    // 非零拷贝模式，使用旧接口拷贝输出
                    memset(frame_data->outputs, 0, sizeof(frame_data->outputs));
                    for (int i = 0; i < app_ctx.io_num.n_output; i++)
                    {
                        frame_data->outputs[i].index = i;
                        frame_data->outputs[i].want_float = (!app_ctx.is_quant);
                    }
                    ret = rknn_outputs_get(app_ctx.rknn_ctx, app_ctx.io_num.n_output, frame_data->outputs, nullptr);
                    if (ret < 0)
                    {
                        ROS_ERROR("rknn_outputs_get fail! ret=%d\n", ret);
                        post_prepare_success = false;
                    }
                // }
                // else{
                //     // 处理输出 (NC1HWC2 -> NCHW)
                //     // 不能用 rknn_outputs_get，因为那个会自动做拷贝和转换。
                //     // 必须手动处理 Output Zero-Copy 的原始数据。
                //     for (int i = 0; i < app_ctx.io_num.n_output; i++) {
                //         // 获取输出维度信息
                //         int channel = app_ctx.output_attrs[i].dims[1]; // 注意用 output_attrs 获取逻辑维度
                //         int h = app_ctx.output_attrs[i].n_dims > 2 ? app_ctx.output_attrs[i].dims[2] : 1;
                //         int w = app_ctx.output_attrs[i].n_dims > 3 ? app_ctx.output_attrs[i].dims[3] : 1;
                //         int zp = app_ctx.output_native_attrs[i].zp;
                //         float scale = app_ctx.output_native_attrs[i].scale;

                //         // 分配 CPU 内存给后处理使用 (这部分必须是 CPU 可读的线性内存)
                //         int size = channel * h * w * sizeof(int8_t); // 假设是 int8 量化
                //         frame_data->output_bufs[i] = malloc(size);
                //         if (frame_data->output_bufs[i] == NULL) {
                //             ROS_ERROR("malloc output buf failed!");
                //             post_prepare_success = false;
                //             break;
                //         }

                //         // 格式转换：从 NPU 内存 (NC1HWC2) -> CPU 内存 (NCHW)
                //         if (app_ctx.output_native_attrs[i].fmt == RKNN_TENSOR_NC1HWC2) {
                //             NC1HWC2_i8_to_NCHW_i8(
                //                 (int8_t *)app_ctx.output_mems[slot][i]->virt_addr, // 源：NPU 内存
                //                 (int8_t *)frame_data->output_bufs[i],              // 目的：CPU 内存
                //                 (int *)app_ctx.output_native_attrs[i].dims,
                //                 channel, h, w, zp, scale
                //             );
                //         } else {
                //             // 如果恰好不是 NC1HWC2，直接拷贝
                //             memcpy(frame_data->output_bufs[i], app_ctx.output_mems[slot][i]->virt_addr, size);
                //         }

                //         // 填充 rknn_output 结构体，欺骗 post_process 函数
                //         frame_data->outputs[i].index = i;
                //         frame_data->outputs[i].want_float = false;
                //         frame_data->outputs[i].is_prealloc = true;
                //         frame_data->outputs[i].buf = frame_data->output_bufs[i]; // 指向转换后的数据
                //         frame_data->outputs[i].size = size;
                //     }
                // }


                // 统一错误处理
                if (!post_prepare_success) {
                    if(app_ctx.is_zero_copy == false){
                        delete[] frame_data->preprocess_img.virt_addr;
                    }
                    else{
                        free_slot_queue.push(slot); // 归还槽位
                    }
                    // 如果 malloc 了一半失败了，delete frame_data 触发析构函数应该能释放已申请的 output_bufs
                    delete frame_data; 
                    continue;
                }

                output.push(frame_data);
            }
        }

        // 后处理线程
        void Postprocess_Thread_Func(ThreadSafeQueue<FrameData*>& output){

            while(ros::ok()){
                FrameData* frame_data = output.pop();
                if(frame_data->is_last == true){
                    delete frame_data;
                    break;
                }

                // 计算真实吞吐量 FPS 
                int64_t now_tick = cv::getTickCount();
                if (last_tick != 0) {
                    // 计算当前帧和上一帧处理完成之间的时间差
                    double diff_sec = (double)(now_tick - last_tick) / cv::getTickFrequency();

                    // 为了防止 FPS 数值跳变剧烈，使用滑动平均滤波
                    double instant_fps = 1.0 / diff_sec;
                    current_fps = current_fps * 0.9 + instant_fps * 0.1; 
                }
                last_tick = now_tick;

                post_process(&(this->app_ctx), frame_data->outputs, &(frame_data->letter_box),
                             this->conf_threshold, this->nms_threshold, &(frame_data->results));

                draw_results(frame_data->ori_img, frame_data->results, current_fps);

                // 写入视频文件
                if(is_save_video && writer.isOpened()){
                    writer.write(frame_data->ori_img);
                }

                rknn_outputs_release(app_ctx.rknn_ctx, app_ctx.io_num.n_output, frame_data->outputs);
                if(app_ctx.is_zero_copy == false){
                    // 释放非零拷贝的输出
                    delete[] frame_data->preprocess_img.virt_addr;
                }
                else{
                    // 处理完毕，归还槽位给 Capture 线程
                    if (frame_data->mem_slot_index != -1) {
                        free_slot_queue.push(frame_data->mem_slot_index);
                    }
                }
                // Zero-Copy 模式已经在 FrameData 的析构函数中 free 了
                delete frame_data;
            }
        }

        void draw_results(cv::Mat& frame, const object_detect_result_list& results, double fps);
        void print_results(const object_detect_result_list& results);
};

int main(int argc,char** argv){
    setlocale(LC_ALL, "zh_CN.utf-8");
    ros::init(argc, argv, "detector_node");

    ros::NodeHandle nh;
    ros::NodeHandle _nh("~"); //私有句柄，用于读取参数

    std::string model_path;
    std::string labels_path;
    std::string video_path;
    std::string output_path;
    float conf_threshold;
    float nms_threshold;
    bool is_async;
    bool is_save_video;
    bool is_zero_copy;

    _nh.param<std::string>("model_path", model_path, "../models/test_int8.rknn");
    _nh.param<std::string>("labels_path", labels_path, "../models/test_labels.txt");
    _nh.param<std::string>("video_path", video_path, "../tennis.mp4");
    _nh.param<std::string>("output_path", output_path, "../result.mp4");
    _nh.param<float>("conf_threshold", conf_threshold, 0.01);
    _nh.param<float>("nms_threshold", nms_threshold, 0.45);
    _nh.param<bool>("is_async", is_async, false);
    _nh.param<bool>("is_save_video", is_save_video, false);
    _nh.param<bool>("is_zero_copy", is_zero_copy, false);
    
    ROS_INFO("读取到的模型路径: %s", model_path.c_str());
    ROS_INFO("读取到的标签路径: %s", labels_path.c_str());
    ROS_INFO("读取到的视频路径: %s", video_path.c_str());
    ROS_INFO("读取到的保存路径: %s", output_path.c_str());
    ROS_INFO("读取到的置信度阈值: %.2f", conf_threshold);
    ROS_INFO("读取到的NMS阈值: %.2f", nms_threshold);
    if (is_async) ROS_INFO("异步模式");
    else ROS_INFO("同步模式");
    if(is_save_video) ROS_INFO("保存检测后的视频");
    else ROS_INFO("不保存检测后的视频");
    if(is_zero_copy) ROS_INFO("使用零拷贝模式");
    else ROS_INFO("不使用零拷贝模式");

    DetectorNode node(model_path,labels_path,video_path,output_path,is_async,is_save_video,is_zero_copy,conf_threshold,nms_threshold,nh);

    if (!is_async){
        return node.runs_Synchronous();
    }
    else{
        return node.runs_Asynchronous();
    }
}


/**
* @brief 在图像上绘制检测框、标签和置信度
* @param frame 需要绘制的图像（引用传递，直接修改原图）
* @param results 检测结果列表
*/
void DetectorNode::draw_results(cv::Mat& frame, const object_detect_result_list& results, double fps) {
    for (int i = 0; i < results.count; i++) {
        const object_detect_result *det = &results.results[i];
        // 计算矩形框坐标
        cv::Rect box(det->box.left, det->box.top, 
                     det->box.right - det->box.left, 
                     det->box.bottom - det->box.top);
        cv::rectangle(frame, box, cv::Scalar(0, 255, 0), 2);
        // 准备标签文本 (类别名:置信度)
        // class_cls_to_name 是在 postprocess.cpp 中定义的函数
        std::string label = std::string(class_cls_to_name(det->cls_id)) + 
                            ":" + std::to_string(det->prop).substr(0, 4);
        // 在框的上方绘制文字标签 (白色，字号0.6)
        cv::putText(frame, label, cv::Point(box.x, box.y - 5), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
     
        ROS_INFO_THROTTLE(1, "当前运行 FPS: %.2f", fps); // 每秒打印一次 FPS
        std::string fps_text = "FPS: " + std::to_string(fps).substr(0, 4);
        
        // 在左上角绘制 FPS (黑色背景，白色字)
        cv::putText(frame, fps_text, cv::Point(20, 40), 
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 0), 4); // 阴影
        cv::putText(frame, fps_text, cv::Point(20, 40), 
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 255), 2); // 黄字            
    }
}

void DetectorNode::print_results(const object_detect_result_list& results) {
    if (results.count == 0) {
        // 如果没检测到目标，每隔一段时间打印一次，证明程序还在跑
        ROS_INFO_THROTTLE(1, "当前帧未检测到任何目标。");
        return;
    }
    ROS_INFO("--- 检测到 %d 个目标 ---", results.count);
    for (int i = 0; i < results.count; i++) {
        const object_detect_result *det = &results.results[i];
        // 获取类别名称 (通过 postprocess.cpp 里的函数)
        const char* name = class_cls_to_name(det->cls_id);
        // 打印详细信息：类别、置信度、矩形框坐标
        ROS_INFO("[%d]: 类别: %s | 置信度: %.2f | 框: [%d, %d, %d, %d]", 
                 i, 
                 name, 
                 det->prop, 
                 det->box.left, det->box.top, det->box.right, det->box.bottom);
    }
}





// image_utils.c 中  convert_image_rga 的代码片段：
// printf("scale=%f dst_box=(%d %d %d %d) allow_slight_change=%d _left_offset=%d _top_offset=%d padding_w=%d padding_h=%d\n",
//     scale, dst_box.left, dst_box.top, dst_box.right, dst_box.bottom, allow_slight_change,
//     _left_offset, _top_offset, padding_w, padding_h);

// printf("fill dst image (x y w h)=(%d %d %d %d) with color=0x%x\n",
//     dst_whole_rect.x, dst_whole_rect.y, dst_whole_rect.width, dst_whole_rect.height, imcolor);
// ret_rga = imfill(rga_buf_dst, dst_whole_rect, imcolor);