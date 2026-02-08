#include "serial_utils/Serial_utils.h"
#include <sys/ioctl.h> 
#include <termios.h> 

Serial::Serial(const Serial_Param& param, const Data_Format& format)
    :sp(iosev,param.getPortName()),data_format(format),serial_param(param)
{
    //配置串口参数
    serialInit(param.getBaudrate());
}

void Serial::serialInit(const int baudrate)
{
    sp.set_option(boost::asio::serial_port::baud_rate(baudrate));    //波特率
    sp.set_option(boost::asio::serial_port::flow_control(boost::asio::serial_port::flow_control::none));//无流空
    sp.set_option(boost::asio::serial_port::parity(boost::asio::serial_port_base::parity::none));//无校验位
    sp.set_option(boost::asio::serial_port::stop_bits(boost::asio::serial_port::stop_bits::one));//一位停止位
    sp.set_option(boost::asio::serial_port::character_size(8));//8字节
}

/**
 * @brief 发送数据到下位机
 * @param cmd 包含负载数据的字节向量
 * @return 如果发送成功返回 true，否则返回 false
**/
bool Serial::SendData(const std::vector<uint8_t>& cmd)
{   
    // 安全检查：防止空数据或数据过短导致下溢
    if (cmd.size() < 2) {
        std::cerr << "Error: SendData cmd size too small!" << std::endl;
        return false;
    }
    
    //计算传入数据长度
    const size_t data_payload_len = cmd.size();//传入数据长度（字节数）

    //计算总帧长度
    const size_t total_len =  this->data_format.getHeaderSize()
                            + data_payload_len
                            + 1  //校验位
                            + this->data_format.getTailSize();  

    std::vector<uint8_t> buff(total_len, 0); //发送数据缓冲区

    //填充帧头
    const uint8_t *header = this->data_format.getHeader();
    size_t header_len = this->data_format.getHeaderSize();
    std::memcpy(&buff[0], header, header_len);

    size_t idx = header_len;

    //填充控制位
    buff[idx++] = cmd[0];

    //填充数据长度位
    buff[idx++] = static_cast<uint8_t>(data_payload_len - 2);

    // 填充有效数据
    if (data_payload_len > 2) {
        std::memcpy(&buff[idx], &cmd[2], data_payload_len - 2);
        idx += (data_payload_len - 2);
    }

    //计算校验位(不包括帧头) 使用CRC-8算法
    uint8_t checksum = 0x00;
    // 校验范围：从 buff[2] (控制位) 开始，到 校验位之前
    for (size_t i = header_len; i < idx; ++i) {
        checksum ^= buff[i];
        for (int k = 0; k < 8; ++k) {
            if (checksum & 0x01) { // 判断最低位 (LSB)
                // 协议规定：右移，异或 0x8C
                checksum = (checksum >> 1) ^ 0x8C;
            } else {
                checksum >>= 1;
            }
        }
    }
    
    //填充校验位
    buff[idx++] = checksum;

    //填充帧尾
    const uint8_t *ender = this->data_format.getEnder();
    size_t ender_len = this->data_format.getTailSize();
    std::memcpy(&buff[idx], ender, ender_len);
    
    //打印出发送数据（调试用）
    std::cout << "Sending data: ";
    printf("total_len = %ld", total_len);
    std::cout << std::endl;
    std::cout << "Sending data: ";
    for (const auto& byte : buff) {
        printf("%02X ", byte);
    }
    std::cout << std::endl;

    //串口发送数据
    try {
        // 使用 boost::asio::buffer 包装 vector 的数据指针和长度
        boost::asio::write(sp, boost::asio::buffer(buff.data(), total_len));
        return true;
    } catch(const boost::system::system_error& e) {
        std::cerr << "Send failed: " << e.what() << std::endl;
        return false;
    }

}

bool Serial::ReadData(std::vector<uint8_t>& data)
{   
    // 检查缓冲区是否有数据
    int bytes_available = 0;
    try {
        ::ioctl(sp.native_handle(), FIONREAD, &bytes_available);
    } catch (...) { return false; }

    // 如果缓冲区是空的，或者连最小帧头(2字节)都不到，直接返回失败
    if (bytes_available < 2) {
        return false; 
    }


    data.clear();
    const uint8_t* header = this->data_format.getHeader();
    const uint8_t* ender = this->data_format.getEnder();

    // 定义超时时间 (毫秒)
    const int TIMEOUT = 20; 

    try {
        // 寻找帧头 (带超时)
        uint8_t byte;
        size_t header_matched = 0;
        size_t header_len = data_format.getHeaderSize();

        // 最大读取字节数保护，防止死循环
        int max_search = bytes_available + 10;
        
        // 读第一个字节
        readWithTimeout(&byte, 1, TIMEOUT);

        while (header_matched < header_len && max_search-- > 0) {
            if (byte == header[header_matched]) {
                data.push_back(byte);
                header_matched++;
                if (header_matched < header_len) {
                    readWithTimeout(&byte, 1, TIMEOUT);
                }
            } else {
                // 匹配失败
                if (header_matched > 0) {
                    data.clear();
                    header_matched = 0;
                    // 当前字节如果等于header[0]，则保留
                    if (byte == header[0]) {
                         data.push_back(byte);
                         header_matched++;
                         readWithTimeout(&byte, 1, TIMEOUT);
                         continue;
                    }
                }
                // 继续读下一个
                readWithTimeout(&byte, 1, TIMEOUT);
            }
        }

        if (header_matched < header_len) return false;

        // 读取 控制位(1) + 数据长度位(1)
        uint8_t info[2];
        readWithTimeout(info, 2, TIMEOUT);
        data.push_back(info[0]); 
        data.push_back(info[1]); 

        const size_t data_payload_len = static_cast<size_t>(info[1]); 
        
        // 计算并读取剩余数据 (Payload + CRC + 尾)
        const size_t remaining_bytes = data_payload_len + 1 + data_format.getTailSize(); 
        
        // 保护,防止数据长度位错误导致分配过大内存
        if (remaining_bytes > 255) { 
             return false; 
        }

        std::vector<uint8_t> body(remaining_bytes);
        readWithTimeout(body.data(), remaining_bytes, TIMEOUT);
        
        // 拼接到主数据
        data.insert(data.end(), body.begin(), body.end());

        // 验证帧尾
        size_t total_len = data.size();
        size_t tail_len = data_format.getTailSize();
        for(size_t i=0; i<tail_len; ++i) {
            if (data[total_len - tail_len + i] != ender[i]) {
                ROS_WARN("Frame Tail Error");
                return false;
            }
        }

        // CRC校验 (CRC-8 Maxim)
        uint8_t recv_sum = data[total_len - tail_len - 1];
        uint8_t calc_sum = 0x00;
        
        // 计算范围: Header之后 ~ CRC之前
        for (size_t i = header_len; i < total_len - tail_len - 1; ++i) {
            calc_sum ^= data[i];
            for (int k = 0; k < 8; ++k) {
                if (calc_sum & 0x01) {
                    calc_sum = (calc_sum >> 1) ^ 0x8C; 
                } else {
                    calc_sum >>= 1;
                }
            }
        }

        if (calc_sum != recv_sum) {
            ROS_WARN("CRC Error: Recv %02X, Calc %02X", recv_sum, calc_sum);
            return false;
        }

        return true;

    } catch (const std::runtime_error& e) {
        return false;
    } catch (const boost::system::system_error& e) {
        ROS_ERROR("Serial System Error: %s", e.what());
        return false;
    }
}


// 辅助函数：带超时的读取
void Serial::readWithTimeout(uint8_t* buf, size_t size, int timeout_ms)
{
    // 如果 io_service 之前的任务已停止，需要重置
    if (iosev.stopped()) {
        iosev.reset();
    }

    bool read_complete = false;
    bool timer_expired = false;
    boost::system::error_code read_ec;

    // 设置定时器
    boost::asio::deadline_timer timer(iosev);
    timer.expires_from_now(boost::posix_time::milliseconds(timeout_ms));

    // 异步等待定时器
    timer.async_wait([&](const boost::system::error_code& error) {
        if (error != boost::asio::error::operation_aborted) {
            timer_expired = true; // 超时触发
            sp.cancel();          // 取消串口读取
        }
    });

    // 异步读取数据
    boost::asio::async_read(sp, boost::asio::buffer(buf, size),
        [&](const boost::system::error_code& error, size_t bytes_transferred) {
            read_complete = true;
            read_ec = error;
            timer.cancel(); // 读取成功，取消定时器
        });

    // 阻塞等待任一结果
    while (!read_complete && !timer_expired) {
        iosev.run_one();
    }

    if (timer_expired) {
        throw std::runtime_error("Serial Read Timeout");
    }
    
    if (read_ec) {
        throw boost::system::system_error(read_ec);
    }
}

/**
 * @brief 从字节数组中解析 float
 * @param data  接收到的字节向量
 * @param index 从第几个字节开始解析
 * @return 解析出的 float 值
 */
float Serial::uint8_to_Float(const std::vector<uint8_t>& data, size_t index) {
    // 安全检查：防止越界
    if (index + 4 > data.size()) {
        std::cerr << "[Error] Buffer overflow when reading float!" << std::endl;
        return 0.0f; 
    }

    float value;
    // &data[index] 获取 vector 中指定位置的内存地址
    std::memcpy(&value, &data[index], 4); 
    return value;
}

//将 float 转换为字节数组
void Serial::Float_to_uint8(const float value, std::vector<uint8_t>& data) {   
    uint8_t bytes[4];
    std::memcpy(bytes, &value, 4); // 将 float 的字节复制到 bytes 数组中
    // 将 bytes 数组的内容追加到 data 向量中
    data.insert(data.end(), bytes, bytes + 4);
}

// 拼接 uint8_t 向量
void Serial::concatVectors(const std::vector<uint8_t>& vec, std::vector<uint8_t>& result) {
    result.reserve(result.size() + vec.size());
    result.insert(result.end(), vec.begin(), vec.end());
}

/**
 * @brief B29协议专用：浮点转Int24并打包 (用于位置/速度控制)
 * @param value 原始浮点值 (如 1.0f)
 * @param scale 缩放比例 (位置通常是100000, 速度通常是10000)
 * @param data  目标容器
 */
void Serial::packFloatB29(float value, float scale, std::vector<uint8_t>& data) {
    // 缩放并转为整型
    int32_t send_val = static_cast<int32_t>(value * scale);
    
    // 取数据 (根据协议控制数据是 POS[23:16], POS[15:8], POS[7:0])
    data.push_back((send_val >> 16) & 0xFF); // High
    data.push_back((send_val >> 8)  & 0xFF); // Middel
    data.push_back((send_val >> 0)  & 0xFF); // Low
}

/**
 * @brief B29协议专用：解包为浮点
 */
float Serial::unpackFloatB29(const std::vector<uint8_t>& data, size_t index, float scale) {
    if (index + 3 > data.size()) return 0.0f;

    // 假设是 3字节 int24 补码还原
    int32_t raw_val = 0;
    raw_val |= (data[index] << 16);
    raw_val |= (data[index+1] << 8);
    raw_val |= (data[index+2]);

    // 处理符号位 (如果 int24 是有符号的)
    if (raw_val & 0x800000) {
        raw_val |= 0xFF000000; // 扩展符号位到 int32
    }

    return static_cast<float>(raw_val) / scale;
}

/**
 * @brief 使用 XmlRpc 读取 YAML 列表并转换为 vector<uint8_t>
 * @param nh 节点句柄
 * @param param_name 参数名
 * @param output 输出的容器
 * @return 是否成功
 */
bool loadByteArrayParam(ros::NodeHandle& nh, const std::string& param_name, std::vector<uint8_t>& output) {
    XmlRpc::XmlRpcValue xml_list;
    
    // 尝试获取参数
    if (!nh.getParam(param_name, xml_list)) {
        ROS_ERROR("Parameter '%s' not found!", param_name.c_str());
        return false;
    }

    // 检查类型是否为数组 (List)
    if (xml_list.getType() != XmlRpc::XmlRpcValue::TypeArray) {
        ROS_ERROR("Parameter '%s' must be a list (e.g., [0x55, 0xAA])", param_name.c_str());
        return false;
    }

    output.clear();
    // 遍历数组
    for (int i = 0; i < xml_list.size(); ++i) {
        // 检查元素是否为整数
        if (xml_list[i].getType() != XmlRpc::XmlRpcValue::TypeInt) {
            ROS_ERROR("Element #%d in '%s' is not an integer.", i, param_name.c_str());
            return false;
        }
        
        // XmlRpcValue 重载了 int() 转换符，可以直接强转
        int val = static_cast<int>(xml_list[i]);
        
        // 截断为 uint8_t 并存入
        output.push_back(static_cast<uint8_t>(val));
    }

    return true;
}