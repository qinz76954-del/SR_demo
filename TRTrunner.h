#pragma once
#ifndef TRT_RUNNER_H
#define TRT_RUNNER_H

#include <string>
#include <vector>
#include <NvInfer.h>  // 引入 TensorRT 头文件

#ifdef DLL1__EXPORTS
// 编译 DLL 时：定义为 dllexport，把符号导出到 DLL 里
#define DLL1__API __declspec(dllexport)
#else
// 使用 DLL 时：定义为 dllimport，从外部 DLL 导入符号
#define DLL1__API __declspec(dllimport)
#endif


#ifdef __cplusplus
extern "C" {
#endif

    // C API for TensorRT Inference
    typedef void* TrtRunnerHandle;  // 定义 TrtRunner 句柄

    // 创建 TrtRunner 实例的函数
    DLL1__API TrtRunnerHandle trtRunnerCreate(const char* enginePath, const char* inputName, const char* outputName);

    // 销毁 TrtRunner 实例的函数
    DLL1__API void trtRunnerDestroy(TrtRunnerHandle handle);

    // 使用 TrtRunner 实例进行推理的函数
    DLL1__API void trtRunnerInfer(TrtRunnerHandle handle, const float* inputCHW, float* outputCHW);

#ifdef __cplusplus
}
#endif

// TrtRunner 类的定义（用于内部实现）
class TrtRunner {
public:
    // 构造函数，加载引擎并设置执行上下文
    TrtRunner(const std::string& enginePath, const std::string& inputName, const std::string& outputName);

    // 析构函数，清理资源
    ~TrtRunner();

    // 推理函数
    void infer(const float* inputCHW, float* outputCHW);

private:
    // 用于引擎处理的私有方法和成员变量
    void loadEngine(const std::string& enginePath);

    nvinfer1::IRuntime* runtime_;           // TensorRT runtime
    nvinfer1::ICudaEngine* engine_;         // TensorRT engine
    nvinfer1::IExecutionContext* context_;   // 推理执行上下文
    int inIdx_, outIdx_;                    // 输入/输出绑定的索引
    size_t inBytes_, outBytes_;             // 输入/输出内存大小
    void* dIn_, * dOut_;                    // 设备上的输入/输出指针
    cudaStream_t stream_;                   // CUDA 流，用于异步操作
};

#endif // TRT_RUNNER_H
