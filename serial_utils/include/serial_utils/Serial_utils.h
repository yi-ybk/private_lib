#ifndef SERIAL_H
#define SERIAL_H

#include <ros/ros.h>
#include <boost/asio.hpp>

class Data_Format
{
    private:    
        std::vector<uint8_t> header;
        std::vector<uint8_t> ender;

    public:
        // 支持 vector 的构造函数
        Data_Format(const std::vector<uint8_t>& head, const std::vector<uint8_t>& end)
            : header(head), ender(end) {}   // 使用初始化列表直接拷贝，高效且安全

        // 拷贝构造函数
        Data_Format(const Data_Format& other) = default;

        size_t getHeaderSize() const { return header.size(); }
        size_t getTailSize() const { return ender.size(); }
        const uint8_t* getHeader() const { return header.data(); }
        const uint8_t* getEnder() const { return ender.data(); }
};

class Serial_Param
{
    private:
        std::string port_name; //串口名称
        int baudrate;    //波特率

    public:     
        Serial_Param(std::string port, int baud)
            : port_name(port), baudrate(baud) {}

        Serial_Param(const Serial_Param& param) = default;

        std::string getPortName() const { return port_name; }
        int getBaudrate() const { return baudrate; }
};

//串口类
class Serial
{
    private:
        Data_Format data_format; //数据格式
        Serial_Param serial_param; //串口参数

        boost::asio::io_service iosev;   //IO服务对象
        boost::asio::serial_port sp;     //串口服务对象
        boost::system::error_code err;   //错误代码对象

        void serialInit(const int baudrate); //串口初始化
        void readWithTimeout(uint8_t* buf, size_t size, int timeout_ms); //带超时的读取函数

    public:
        Serial(const Serial_Param& param, const Data_Format& format); //初始化串口，打开串口
        
        bool isOpen(){ return sp.is_open(); }; //串口是否打开

        bool SendData(const std::vector<uint8_t>& cmd);  //发送数据
        bool ReadData(std::vector<uint8_t>& data);  //读取数据

        // 通用工具
        float uint8_to_Float(const std::vector<uint8_t>& data, size_t index); //从字节数组中解析 float
        void Float_to_uint8(const float value, std::vector<uint8_t>& data); //将 float 转换为字节数组
        void concatVectors(const std::vector<uint8_t>& vec, std::vector<uint8_t>& result); //拼接 uint8_t 向量

        // B29协议专用工具
        void packFloatB29(float value, float scale, std::vector<uint8_t>& data); //B29协议专用：浮点转Int24并打包
        float unpackFloatB29(const std::vector<uint8_t>& data, size_t index, float scale); //B29协议专用：解包为浮点
};

// 全局辅助函数声明：加载 YAML 数组参数
bool loadByteArrayParam(ros::NodeHandle& nh, const std::string& param_name, 
                        std::vector<uint8_t>& output);


#endif