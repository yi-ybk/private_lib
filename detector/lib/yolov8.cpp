// Copyright (c) 2023 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "yolov8/yolov8.h"
#include "yolov8/common.h"
#include "yolov8/file_utils.h"
#include "yolov8/image_utils.h"

static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    ROS_INFO("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
           "zp=%d, scale=%f\n",
           attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
           attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

int init_yolov8_model(const char *model_path, rknn_app_context_t *app_ctx)
{
    int ret;
    int model_len = 0;
    char *model;
    rknn_context ctx = 0;

    // Load RKNN Model
    model_len = read_data_from_file(model_path, &model);
    if (model == NULL)
    {
        ROS_ERROR("load_model fail!\n");
        return -1;
    }

    ret = rknn_init(&ctx, model, model_len, 0, NULL);
    free(model);
    if (ret < 0)
    {
        ROS_ERROR("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    // Get Model Input Output Number
    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC)
    {
        ROS_ERROR("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    ROS_INFO("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    // Get Model Input Info
    printf("input tensors:\n");
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++)
    {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            ROS_ERROR("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i]));
    }

    // Get Model Output Info
    ROS_INFO("output tensors:\n");
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            ROS_ERROR("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(output_attrs[i]));
    }

    // Set to context
    app_ctx->rknn_ctx = ctx;

    // TODO
    if (output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && output_attrs[0].type == RKNN_TENSOR_INT8)
    {
        app_ctx->is_quant = true;
    }
    else
    {
        app_ctx->is_quant = false;
    }

    app_ctx->io_num = io_num;
    app_ctx->input_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW)
    {
        ROS_INFO("model is NCHW input fmt\n");
        app_ctx->model_channel = input_attrs[0].dims[1];
        app_ctx->model_height = input_attrs[0].dims[2];
        app_ctx->model_width = input_attrs[0].dims[3];
    }
    else
    {
        ROS_INFO("model is NHWC input fmt\n");
        app_ctx->model_height = input_attrs[0].dims[1];
        app_ctx->model_width = input_attrs[0].dims[2];
        app_ctx->model_channel = input_attrs[0].dims[3];
    }
    ROS_INFO("model input height=%d, width=%d, channel=%d\n",
           app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);

    return 0;
}

int release_yolov8_model(rknn_app_context_t *app_ctx)
{    
    if (app_ctx == NULL) {
        return -1;
    }

    if (app_ctx->input_attrs != NULL)
    {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }
    if (app_ctx->output_attrs != NULL)
    {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }

    if(app_ctx->is_zero_copy == true){
        if (app_ctx->input_native_attrs != NULL) {
            free(app_ctx->input_native_attrs);
            app_ctx->input_native_attrs = NULL;
        }
        if (app_ctx->output_native_attrs != NULL) {
            free(app_ctx->output_native_attrs);
            app_ctx->output_native_attrs = NULL;
        }

        int ret;
        // 释放输入内存池 (Input Memory Pool)
        for (int j = 0; j < app_ctx->pool_size; j++) {
            // YOLO 只有 1 个输入节点，但为了通用性这里用了 input_mems[j][0]
            if (app_ctx->input_mems[j][0] != NULL) {
                ret = rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->input_mems[j][0]);
                if (ret != RKNN_SUCC) {
                    printf("rknn_destroy_mem input_mems[%d][0] fail! ret=%d\n", j, ret);
                }
                app_ctx->input_mems[j][0] = NULL;
            }
        }

        // 释放输出内存池 (Output Memory Pool)
        for (int j = 0; j < app_ctx->pool_size; j++) {
            for (int i = 0; i < app_ctx->io_num.n_output; i++) {
                if (app_ctx->output_mems[j][i] != NULL) {
                    ret = rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->output_mems[j][i]);
                    if (ret != RKNN_SUCC) {
                        printf("rknn_destroy_mem output_mems[%d][%d] fail! ret=%d\n", j, i, ret);
                    }
                    app_ctx->output_mems[j][i] = NULL;
                }
            }
        }
    } 

    // 最后销毁 rknn context
    if (app_ctx->rknn_ctx != 0) {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }   

    return 0;
}

int inference_yolov8_model(rknn_app_context_t *app_ctx, 
                                   image_buffer_t *img, 
                                   object_detect_result_list *od_results,
                                   const float conf_threshold, 
                                   const float nms_threshold)
{
    int ret;
    image_buffer_t dst_img;
    letterbox_t letter_box;
    rknn_input inputs[app_ctx->io_num.n_input];
    rknn_output outputs[app_ctx->io_num.n_output];
    
    int bg_color = 114;

    if ((!app_ctx) || !(img) || (!od_results))
    {
        return -1;
    }

    memset(od_results, 0x00, sizeof(*od_results));
    memset(&letter_box, 0, sizeof(letterbox_t));
    memset(&dst_img, 0, sizeof(image_buffer_t));
    memset(inputs, 0, sizeof(inputs));
    memset(outputs, 0, sizeof(outputs));

    // Pre Process
    dst_img.width = app_ctx->model_width;
    dst_img.height = app_ctx->model_height;
    dst_img.format = IMAGE_FORMAT_RGB888;
    dst_img.size = get_image_size(&dst_img);
    dst_img.virt_addr = (unsigned char *)malloc(dst_img.size);
    if (dst_img.virt_addr == NULL)
    {
        ROS_ERROR("malloc buffer size:%d fail!\n", dst_img.size);
        return -1;
    }

    // letterbox
    ret = convert_image_with_letterbox(img, &dst_img, &letter_box, bg_color);
    if (ret < 0)
    {
        ROS_ERROR("convert_image_with_letterbox fail! ret=%d\n", ret);
        return -1;
    }

    // Set Input Data
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].size = app_ctx->model_width * app_ctx->model_height * app_ctx->model_channel;
    inputs[0].buf = dst_img.virt_addr;

    ret = rknn_inputs_set(app_ctx->rknn_ctx, app_ctx->io_num.n_input, inputs);
    if (ret < 0)
    {
        ROS_ERROR("rknn_input_set fail! ret=%d\n", ret);
        return -1;
    }

    // Run
    ROS_INFO("rknn_run\n");
    ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    if (ret < 0)
    {
        ROS_ERROR("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    // Get Output
    memset(outputs, 0, sizeof(outputs));
    for (int i = 0; i < app_ctx->io_num.n_output; i++)
    {
        outputs[i].index = i;
        outputs[i].want_float = (!app_ctx->is_quant);
    }
    ret = rknn_outputs_get(app_ctx->rknn_ctx, app_ctx->io_num.n_output, outputs, NULL);
    if (ret < 0)
    {
        ROS_ERROR("rknn_outputs_get fail! ret=%d\n", ret);
        goto out;
    }

    // Post Process
    post_process(app_ctx, outputs, &letter_box, conf_threshold, nms_threshold, od_results);

    // Remeber to release rknn output
    rknn_outputs_release(app_ctx->rknn_ctx, app_ctx->io_num.n_output, outputs);

out:
    if (dst_img.virt_addr != NULL)
    {
        free(dst_img.virt_addr);
    }

    return ret;
}

int preprocess(FrameData* frame_data,cv::Mat& origin_frame,rknn_app_context_t *app_ctx){
    if (!app_ctx){ return -1; }

    memset(&(frame_data->results), 0x00, sizeof(frame_data->results));
    memset(&(frame_data->letter_box), 0, sizeof(frame_data->letter_box));
    memset(&(frame_data->preprocess_img), 0, sizeof(image_buffer_t));

    // Pre Process
    frame_data->preprocess_img.width  = app_ctx->model_width;
    frame_data->preprocess_img.height = app_ctx->model_height;
    frame_data->preprocess_img.format = IMAGE_FORMAT_RGB888;
    frame_data->preprocess_img.size   = get_image_size(&(frame_data->preprocess_img));

    if(app_ctx->is_zero_copy == false){
        frame_data->preprocess_img.virt_addr = new unsigned char[frame_data->preprocess_img.size];  // 分配内存
        if (frame_data->preprocess_img.virt_addr == NULL)
        {
            ROS_ERROR("new buffer size:%d fail!\n", frame_data->preprocess_img.size);
            return -1;
        }
    }
    else{
        // Zero-Copy 模式
        int slot = frame_data->mem_slot_index;
        if (slot < 0 || slot >= MEM_POOL_SIZE){
            ROS_ERROR("FATAL: Invalid memory slot %d. Slot must be in [0, %d).", slot, MEM_POOL_SIZE);
            return -1;
        }

        // Zero-Copy 模式下，预处理直接写入内存池
        // 使用内存池中的某个槽位
        frame_data->preprocess_img.fd = app_ctx->input_mems[slot][0]->fd; // 确保 preprocess_img (dst) 的 FD 和 VirtAddr 都正确赋值
        frame_data->preprocess_img.virt_addr = (unsigned char*)app_ctx->input_mems[slot][0]->virt_addr;
        if (frame_data->preprocess_img.virt_addr == NULL)
        {
            ROS_ERROR("malloc buffer size:%d fail!\n", frame_data->preprocess_img.size);
            return -1;
        }
    }

    // 将 OpenCV 默认的 BGR 转换为 RGB
    cv::Mat rgb_frame;
    cv::cvtColor(origin_frame, rgb_frame, cv::COLOR_BGR2RGB);

    image_buffer_t rgb_image;
    memset(&rgb_image, 0, sizeof(image_buffer_t));
    rgb_image.width = rgb_frame.cols;
    rgb_image.height = rgb_frame.rows;
    rgb_image.format = IMAGE_FORMAT_RGB888; 
    rgb_image.virt_addr = rgb_frame.data;       // 直接指向 Mat 的数据内存
    rgb_image.fd = -1; // [重要] 源图是Mat，没有FD，设为-1或0
    rgb_image.size = rgb_frame.cols * rgb_frame.rows * 3;

    int bg_color = 114; // letterbox填充的背景色

    // letterbox
    int ret = convert_image_with_letterbox(&rgb_image, &(frame_data->preprocess_img), &(frame_data->letter_box), bg_color);
    if (ret < 0)
    {
        ROS_ERROR("convert_image_with_letterbox fail! ret=%d\n", ret);
        return -1;
    }


    return 0;
}

int NC1HWC2_i8_to_NCHW_i8(const int8_t *src, int8_t *dst, int *dims, int channel, int h, int w, int zp, float scale) {
    int batch  = dims[0];
    int C1     = dims[1];
    int C2     = dims[4];
    int hw_src = dims[2] * dims[3];
    int hw_dst = h * w;
    for (int i = 0; i < batch; i++) {
        const int8_t *src_b = src + i * C1 * hw_src * C2;
        int8_t       *dst_b = dst + i * channel * hw_dst;
        for (int c = 0; c < channel; ++c) {
            int           plane  = c / C2;
            const int8_t *src_bc = plane * hw_src * C2 + src_b;
            int           offset = c % C2;
            for (int cur_h = 0; cur_h < h; ++cur_h)
                for (int cur_w = 0; cur_w < w; ++cur_w) {
                    int cur_hw                 = cur_h * w + cur_w;
                    dst_b[c * hw_dst + cur_hw] = src_bc[C2 * cur_hw + offset] ; // int8-->int8
                }
        }
    }

    return 0;
}

int init_yolov8_model_zero_copy(const char *model_path, rknn_app_context_t *app_ctx) {
    int ret;
    int model_len = 0;
    char *model;
    rknn_context ctx = 0;

    // Load RKNN Model
    model_len = read_data_from_file(model_path, &model);
    if (model == NULL) {
        printf("load_model fail!\n");
        return -1;
    }

    ret = rknn_init(&ctx, model, model_len, 0, NULL);
    free(model);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    // Get Model Input Output Number
    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    // Query & Save Input Native Attributes
    // 先保存到 app_ctx，这样后续无论同步异步都能用
    app_ctx->input_native_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    memset(app_ctx->input_native_attrs, 0, io_num.n_input * sizeof(rknn_tensor_attr));

    // Get Model Input Info
    printf("input tensors:\n");
    for (int i = 0; i < io_num.n_input; i++) {
        app_ctx->input_native_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &(app_ctx->input_native_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query input native attr fail!\n");
            return -1;
        }
        dump_tensor_attr(&(app_ctx->input_native_attrs[i]));
    }

    // default input type is int8 (normalize and quantize need compute in outside)
    // if set uint8, will fuse normalize and quantize to npu (Zero-Copy 关键)
    app_ctx->input_native_attrs[0].type = RKNN_TENSOR_UINT8;

    // Create Input Memory Pool
    // 同步只申请1个，异步申请池大小
    if(app_ctx->is_async == false){
        app_ctx->pool_size = 1;
    } 
    else{
        app_ctx->pool_size = MEM_POOL_SIZE;
    } 

    for (int j = 0; j < app_ctx->pool_size; j++) {
        // 使用已保存到 app_ctx 的属性创建内存
        app_ctx->input_mems[j][0] = rknn_create_mem(ctx, app_ctx->input_native_attrs[0].size_with_stride);
        if (app_ctx->input_mems[j][0] == NULL) {
            printf("rknn_create_mem input[%d] fail!\n", j);
            return -1;
        }
    }

    if(app_ctx->is_async == false){
        // Set input tensor memory [同步模式特有] 立即绑定
        ret = rknn_set_io_mem(ctx, app_ctx->input_mems[0][0], &(app_ctx->input_native_attrs[0]));
        if (ret < 0) {
            printf("input_mems rknn_set_io_mem fail! ret=%d\n", ret);
            return -1;
        }
    }
    // 注意：异步模式下不需要现在绑定输入内存（rknn_set_io_mem），运行时会动态绑定

    // Query & Save Output Native Attributes
    app_ctx->output_native_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memset(app_ctx->output_native_attrs, 0, io_num.n_output * sizeof(rknn_tensor_attr));

    // Get Model Output Info
    printf("output tensors:\n");
    for (int i = 0; i < io_num.n_output; i++) {
        app_ctx->output_native_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &(app_ctx->output_native_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query output native attr fail!\n");
            return -1;
        }
        dump_tensor_attr(&(app_ctx->output_native_attrs[i]));
    }

    // Create Output Memory Pool
    // for (int j = 0; j < app_ctx->pool_size; j++) {
    //     for (int i = 0; i < io_num.n_output; ++i) {
    //         app_ctx->output_mems[j][i] = rknn_create_mem(ctx, app_ctx->output_native_attrs[i].size_with_stride);
    //         if (app_ctx->output_mems[j][i] == NULL) {
    //             printf("rknn_create_mem output pool[%d] index[%d] fail!\n", j, i);
    //             return -1;
    //         }
    //     }
    // }

    // // Set output tensor memory [同步模式特有] 立即绑定
    // if(app_ctx->is_async == false){
    //     for (uint32_t i = 0; i < io_num.n_output; ++i) {
    //         ret = rknn_set_io_mem(ctx, app_ctx->output_mems[0][i], &(app_ctx->output_native_attrs[i]));
    //         if (ret < 0) {
    //             printf("output_mems rknn_set_io_mem fail! ret=%d\n", ret);
    //             return -1;
    //         }
    //     }
    // }
    // 注意：异步模式下不需要现在绑定输出内存（rknn_set_io_mem），运行时会动态绑定

    // Set to context
    app_ctx->rknn_ctx = ctx;

    // TODO,标记模型是否为量化版
    if (app_ctx->output_native_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && app_ctx->output_native_attrs[0].type == RKNN_TENSOR_INT8) {
        app_ctx->is_quant = true;
    } else {
        app_ctx->is_quant = false;
    }

    size_t input_attrs_size = io_num.n_input * sizeof(rknn_tensor_attr);
    rknn_tensor_attr *input_attrs = (rknn_tensor_attr *)malloc(input_attrs_size);
    memset(input_attrs, 0, input_attrs_size); // 正确
    for (int i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
    }

    size_t output_attrs_size = io_num.n_output * sizeof(rknn_tensor_attr);
    rknn_tensor_attr *output_attrs = (rknn_tensor_attr *)malloc(output_attrs_size);
    memset(output_attrs, 0, output_attrs_size);
    for (int i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
    }

    app_ctx->io_num = io_num;
    app_ctx->input_attrs = input_attrs;
    app_ctx->output_attrs = output_attrs;

    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW) {
        printf("model is NCHW input fmt\n");
        app_ctx->model_channel = input_attrs[0].dims[1];
        app_ctx->model_height = input_attrs[0].dims[2];
        app_ctx->model_width = input_attrs[0].dims[3];
    } else {
        printf("model is NHWC input fmt\n");
        app_ctx->model_height = input_attrs[0].dims[1];
        app_ctx->model_width = input_attrs[0].dims[2];
        app_ctx->model_channel = input_attrs[0].dims[3];
    }
    printf("model input height=%d, width=%d, channel=%d\n",
           app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);

    return 0;
}

