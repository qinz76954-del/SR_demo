//#include "pch.h"  // 如果使用预编译头文件（PCH），否则可以去掉
//#include "TrtRunner.h"
//#include <NvInfer.h>
//#include <cuda_runtime.h>
//#include <stdexcept>
//#include <memory>
//#include <iostream>
//#include <fstream>
//#include <filesystem>
//#include <algorithm>
//#include <opencv2/opencv.hpp>
//#include <string>
//#include <vector>
//#include <cmath>
//#include <chrono>
//#include <iomanip>
//namespace fs = std::filesystem;
//
//
//#define CUDA_CHECK(call) do { \
//  cudaError_t e = (call); \
//  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e)); \
//} while(0)
//
//struct TrtLogger : public nvinfer1::ILogger {
//    void log(Severity s, const char* msg) noexcept override {
//        if (s <= Severity::kWARNING) std::cerr << "[TRT] " << msg << "\n";
//    }
//};
//
//
//static std::vector<uint8_t> readFile(const std::string& path) {
//    std::ifstream f(path, std::ios::binary);
//    if (!f) throw std::runtime_error("Cannot open: " + path);
//    f.seekg(0, std::ios::end);
//    size_t n = (size_t)f.tellg();
//    f.seekg(0, std::ios::beg);
//    std::vector<uint8_t> buf(n);
//    f.read((char*)buf.data(), n);
//    return buf;
//}
//
//
//static inline int reflect101(int p, int len) {
//    if (len <= 1) return 0;
//    while (p < 0 || p >= len) {
//        if (p < 0) p = -p;                 // -1 -> 1
//        if (p >= len) p = 2 * len - 2 - p; // len -> len-2
//    }
//    return p;
//}
//
//
//static void extractPatchReflectRGB(
//    const std::vector<float>& imgRGB, int H, int W,
//    int x0, int y0, int patchW, int patchH,
//    std::vector<float>& outPatch /*HWC RGB*/) {
//    outPatch.resize((size_t)patchH * patchW * 3);
//    for (int y = 0; y < patchH; ++y) {
//        int sy = reflect101(y0 + y, H);
//        for (int x = 0; x < patchW; ++x) {
//            int sx = reflect101(x0 + x, W);
//            size_t src = ((size_t)sy * W + sx) * 3;
//            size_t dst = ((size_t)y * patchW + x) * 3;
//            outPatch[dst + 0] = imgRGB[src + 0];
//            outPatch[dst + 1] = imgRGB[src + 1];
//            outPatch[dst + 2] = imgRGB[src + 2];
//        }
//    }
//}
//
//// HWC RGB -> CHW
//static void hwcToChw(const std::vector<float>& hwc, int H, int W, std::vector<float>& chw) {
//    chw.resize((size_t)3 * H * W);
//    for (int y = 0; y < H; ++y) {
//        for (int x = 0; x < W; ++x) {
//            size_t s = ((size_t)y * W + x) * 3;
//            size_t idx = (size_t)y * W + x;
//            chw[0 * (size_t)H * W + idx] = hwc[s + 0];
//            chw[1 * (size_t)H * W + idx] = hwc[s + 1];
//            chw[2 * (size_t)H * W + idx] = hwc[s + 2];
//        }
//    }
//}
//
//// CHW -> HWC RGB
//static void chwToHwc(const std::vector<float>& chw, int H, int W, std::vector<float>& hwc) {
//    hwc.resize((size_t)H * W * 3);
//    for (int y = 0; y < H; ++y) {
//        for (int x = 0; x < W; ++x) {
//            size_t idx = (size_t)y * W + x;
//            size_t d = ((size_t)y * W + x) * 3;
//            hwc[d + 0] = chw[0 * (size_t)H * W + idx];
//            hwc[d + 1] = chw[1 * (size_t)H * W + idx];
//            hwc[d + 2] = chw[2 * (size_t)H * W + idx];
//        }
//    }
//}
//
//class TrtRunner {
//public:
//    TrtRunner(const std::string& enginePath,
//        const std::string& inputName,
//        const std::string& outputName)
//        : inName_(inputName), outName_(outputName) {
//        logger_ = std::make_unique<TrtLogger>();
//        auto data = readFile(enginePath);
//
//        runtime_.reset(nvinfer1::createInferRuntime(*logger_));
//        if (!runtime_) throw std::runtime_error("createInferRuntime failed");
//
//        engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
//        if (!engine_) throw std::runtime_error("deserializeCudaEngine failed");
//
//        context_.reset(engine_->createExecutionContext());
//        if (!context_) throw std::runtime_error("createExecutionContext failed");
//
//        inIdx_ = engine_->getBindingIndex(inName_.c_str());
//        outIdx_ = engine_->getBindingIndex(outName_.c_str());
//        if (inIdx_ < 0 || outIdx_ < 0) throw std::runtime_error("binding name not found");
//
//
//        // input: 1x3x64x64, output: 1x3x256x256, fp32
//        inH_ = 64;  inW_ = 64;
//        outH_ = 256; outW_ = 256;
//
//        size_t inElems = (size_t)1 * 3 * inH_ * inW_;
//        size_t outElems = (size_t)1 * 3 * outH_ * outW_;
//        inBytes_ = inElems * sizeof(float);
//        outBytes_ = outElems * sizeof(float);
//
//        CUDA_CHECK(cudaMalloc(&dIn_, inBytes_));
//        CUDA_CHECK(cudaMalloc(&dOut_, outBytes_));
//        CUDA_CHECK(cudaStreamCreate(&stream_));
//    }
//
//    ~TrtRunner() {
//        if (stream_) cudaStreamDestroy(stream_);
//        if (dIn_) cudaFree(dIn_);
//        if (dOut_) cudaFree(dOut_);
//    }
//
//    // inputCHW: 3x64x64 float, outputCHW: 3x256x256 float
//    void infer(const float* inputCHW, float* outputCHW) {
//        CUDA_CHECK(cudaMemcpyAsync(dIn_, inputCHW, inBytes_, cudaMemcpyHostToDevice, stream_));
//
//        void* bindings[2];
//        bindings[inIdx_] = dIn_;
//        bindings[outIdx_] = dOut_;
//
//        bool ok = context_->enqueueV2(bindings, stream_, nullptr);
//        if (!ok) throw std::runtime_error("enqueueV2 failed");
//
//        CUDA_CHECK(cudaMemcpyAsync(outputCHW, dOut_, outBytes_, cudaMemcpyDeviceToHost, stream_));
//        CUDA_CHECK(cudaStreamSynchronize(stream_));
//    }
//
//    int inH() const { return inH_; }
//    int inW() const { return inW_; }
//    int outH() const { return outH_; }
//    int outW() const { return outW_; }
//
//private:
//    struct RuntimeDeleter { void operator()(nvinfer1::IRuntime* p) const { if (p) p->destroy(); } };
//    struct EngineDeleter { void operator()(nvinfer1::ICudaEngine* p) const { if (p) p->destroy(); } };
//    struct CtxDeleter { void operator()(nvinfer1::IExecutionContext* p) const { if (p) p->destroy(); } };
//
//    std::unique_ptr<TrtLogger> logger_;
//    std::unique_ptr<nvinfer1::IRuntime, RuntimeDeleter> runtime_{ nullptr };
//    std::unique_ptr<nvinfer1::ICudaEngine, EngineDeleter>  engine_{ nullptr };
//    std::unique_ptr<nvinfer1::IExecutionContext, CtxDeleter> context_{ nullptr };
//
//    std::string inName_, outName_;
//    int inIdx_{ -1 }, outIdx_{ -1 };
//
//    int inH_{ 64 }, inW_{ 64 };
//    int outH_{ 256 }, outW_{ 256 };
//    size_t inBytes_{ 0 }, outBytes_{ 0 };
//
//    void* dIn_{ nullptr };
//    void* dOut_{ nullptr };
//    cudaStream_t stream_{ nullptr };
//};
//
//static std::vector<float> buildFeatherWeights(int H, int W, int feather) {
//    std::vector<float> w((size_t)H * W, 1.0f);
//    for (int y = 0; y < H; ++y) {
//        float wy = 1.0f;
//        if (y < feather) wy = (float)(y + 1) / feather;
//        else if (y > H - 1 - feather) wy = (float)(H - y) / feather;
//        for (int x = 0; x < W; ++x) {
//            float wx = 1.0f;
//            if (x < feather) wx = (float)(x + 1) / feather;
//            else if (x > W - 1 - feather) wx = (float)(W - x) / feather;
//            w[(size_t)y * W + x] = std::min(wx, wy);
//        }
//    }
//    return w;
//}
//
//
//static bool isImageFile(const fs::path& p) {
//    if (!p.has_extension()) return false;
//    std::string ext = p.extension().string();
//    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char)std::tolower(c); });
//
//    // 你常见的都加上；需要啥再扩展
//    static const std::vector<std::string> exts = {
//        ".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"
//    };
//    return std::find(exts.begin(), exts.end(), ext) != exts.end();
//}
//
//
////单次推理图片
//static void runOneImage(const fs::path& inPath, const fs::path& outPath, TrtRunner& trt) {
//
//    // Read image (keep 8/16bit + alpha if exists)
//    cv::Mat img = cv::imread(inPath.string(), cv::IMREAD_UNCHANGED);
//    if (img.empty()) {
//        throw std::runtime_error("Failed to read image: " + inPath.string() + " empty!");
//    }
//
//    int H = img.rows, W = img.cols;
//    bool is16 = (img.depth() == CV_16U);
//    float max_range = is16 ? 65535.0f : 255.0f;
//
//    // Split modes like your python:
//    // - Gray -> RGB (3ch)
//    // - BGRA -> RGB + alpha
//    // - BGR -> RGB
//    cv::Mat alpha;
//    cv::Mat bgr;
//
//    if (img.channels() == 1) {
//        cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
//    }
//    else if (img.channels() == 4) {
//        std::vector<cv::Mat> ch;
//        cv::split(img, ch);
//        alpha = ch[3];
//        cv::merge(std::vector<cv::Mat>{ch[0], ch[1], ch[2]}, bgr); // BGR
//    }
//    else {
//        bgr = img;
//    }
//
//    cv::Mat rgb;
//    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
//
//    // Convert to float [0,1]
//    cv::Mat rgb_f;
//    rgb.convertTo(rgb_f, CV_32FC3, 1.0 / max_range);
//
//    // Copy to HWC float vector
//    std::vector<float> imgRGB((size_t)H * W * 3);
//    for (int y = 0; y < H; ++y) {
//        const cv::Vec3f* row = rgb_f.ptr<cv::Vec3f>(y);
//        for (int x = 0; x < W; ++x) {
//            size_t i = ((size_t)y * W + x) * 3;
//            imgRGB[i + 0] = row[x][0];
//            imgRGB[i + 1] = row[x][1];
//            imgRGB[i + 2] = row[x][2];
//        }
//    }
//
//    const int inTile = trt.inW();   // 64
//    const int outTile = trt.outW();  // 256
//    const int scale = outTile / inTile; // 4
//
//    const int outH = H * scale;
//    const int outW = W * scale;
//
//    // Overlap tiling
//    int strideIn = 64;
//    int feather = 8;
//    auto wmap = buildFeatherWeights(outTile, outTile, feather);
//
//    std::vector<float> acc((size_t)outH * outW * 3, 0.0f);
//    std::vector<float> wacc((size_t)outH * outW, 0.0f);
//
//    std::vector<float> patchHWC, patchCHW(3 * inTile * inTile);
//    std::vector<float> outCHW(3 * outTile * outTile), outHWC;
//
//    for (int y0 = 0; y0 < H; y0 += strideIn) {
//        for (int x0 = 0; x0 < W; x0 += strideIn) {
//
//            extractPatchReflectRGB(imgRGB, H, W, x0, y0, inTile, inTile, patchHWC);
//            hwcToChw(patchHWC, inTile, inTile, patchCHW);
//
//            trt.infer(patchCHW.data(), outCHW.data());
//            for (auto& v : outCHW) v = std::min(1.0f, std::max(0.0f, v));
//
//            chwToHwc(outCHW, outTile, outTile, outHWC);
//
//            int oy0 = y0 * scale;
//            int ox0 = x0 * scale;
//            for (int oy = 0; oy < outTile; ++oy) {
//                int ty = oy0 + oy;
//                if (ty < 0 || ty >= outH) continue;
//                for (int ox = 0; ox < outTile; ++ox) {
//                    int tx = ox0 + ox;
//                    if (tx < 0 || tx >= outW) continue;
//
//                    float w = wmap[(size_t)oy * outTile + ox];
//                    size_t oPix = (size_t)ty * outW + tx;
//                    size_t o3 = oPix * 3;
//                    size_t p3 = ((size_t)oy * outTile + ox) * 3;
//
//                    acc[o3 + 0] += outHWC[p3 + 0] * w;
//                    acc[o3 + 1] += outHWC[p3 + 1] * w;
//                    acc[o3 + 2] += outHWC[p3 + 2] * w;
//                    wacc[oPix] += w;
//                }
//            }
//        }
//    }
//
//    for (int y = 0; y < outH; ++y) {
//        for (int x = 0; x < outW; ++x) {
//            size_t idx = (size_t)y * outW + x;
//            float w = wacc[idx];
//            if (w <= 1e-8f) w = 1.0f;
//            size_t i3 = idx * 3;
//            acc[i3 + 0] /= w;
//            acc[i3 + 1] /= w;
//            acc[i3 + 2] /= w;
//        }
//    }
//
//    cv::Mat outRGB(outH, outW, CV_32FC3);
//    for (int y = 0; y < outH; ++y) {
//        cv::Vec3f* row = outRGB.ptr<cv::Vec3f>(y);
//        for (int x = 0; x < outW; ++x) {
//            size_t i3 = ((size_t)y * outW + x) * 3;
//            row[x] = cv::Vec3f(acc[i3 + 0], acc[i3 + 1], acc[i3 + 2]);
//        }
//    }
//
//    cv::Mat outBGRf;
//    cv::cvtColor(outRGB, outBGRf, cv::COLOR_RGB2BGR);
//
//    cv::Mat outFinal;
//    if (img.channels() == 1) {
//        cv::Mat gray;
//        cv::cvtColor(outBGRf, gray, cv::COLOR_BGR2GRAY);
//        if (is16) gray.convertTo(outFinal, CV_16U, 65535.0);
//        else      gray.convertTo(outFinal, CV_8U, 255.0);
//    }
//    else if (img.channels() == 4) {
//        cv::Mat alphaUp;
//        cv::resize(alpha, alphaUp, cv::Size(outW, outH), 0, 0, cv::INTER_LINEAR);
//
//        cv::Mat bgrU;
//        if (is16) outBGRf.convertTo(bgrU, CV_16UC3, 65535.0);
//        else      outBGRf.convertTo(bgrU, CV_8UC3, 255.0);
//
//        cv::Mat bgra;
//        cv::cvtColor(bgrU, bgra, cv::COLOR_BGR2BGRA);
//        std::vector<cv::Mat> ch;
//        cv::split(bgra, ch);
//        ch[3] = alphaUp;
//        cv::merge(ch, outFinal);
//    }
//    else {
//        if (is16) outBGRf.convertTo(outFinal, CV_16UC3, 65535.0);
//        else      outBGRf.convertTo(outFinal, CV_8UC3, 255.0);
//    }
//
//    auto parent = outPath.parent_path();
//    if (!parent.empty()) {
//        fs::create_directories(parent);
//    }
//
//    if (!cv::imwrite(outPath.string(), outFinal)) {
//        throw std::runtime_error("imwrite failed: " + outPath.string());
//    }
//}
//
//
//
//// 1. 导出 TrtRunner 实例的创建函数
//extern "C" __declspec(dllexport) TrtRunner* createTrtRunner(const std::string& enginePath, const std::string& inputName, const std::string& outputName) {
//    return new TrtRunner(enginePath, inputName, outputName);
//}
//
//// 2. 导出 TrtRunner 实例的销毁函数
//extern "C" __declspec(dllexport) void destroyTrtRunner(TrtRunner* runner) {
//    delete runner;
//}
//
//// 3. 导出推理函数
//extern "C" __declspec(dllexport) void infer(TrtRunner* runner, const float* inputCHW, float* outputCHW) {
//    if (runner) {
//        runner->infer(inputCHW, outputCHW); // 调用 TrtRunner 的推理方法
//    }
//}

#include "pch.h"  // 如果使用预编译头文件（PCH），否则可以去掉
#include "TrtRunner.h"
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <memory>
#include <iostream>
#include <fstream>

#define CUDA_CHECK(call) do { \
  cudaError_t e = (call); \
  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e)); \
} while(0)

struct TrtLogger : public nvinfer1::ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::cerr << "[TRT] " << msg << "\n";
    }
};



TrtRunner::TrtRunner(const std::string& enginePath, const std::string& inputName, const std::string& outputName) {
    // Initialize TensorRT logger
    TrtLogger logger;

    // Load the TensorRT engine
    loadEngine(enginePath);

    // Create the execution context
    context_ = engine_->createExecutionContext();
    if (!context_) {
        throw std::runtime_error("Failed to create execution context.");
    }

    // Get the indices for input and output bindings
    inIdx_ = engine_->getBindingIndex(inputName.c_str());
    outIdx_ = engine_->getBindingIndex(outputName.c_str());
    if (inIdx_ < 0 || outIdx_ < 0) {
        throw std::runtime_error("Binding name not found for input or output.");
    }

    // Determine input and output memory size
    nvinfer1::Dims inputDims = engine_->getBindingDimensions(inIdx_);
    nvinfer1::Dims outputDims = engine_->getBindingDimensions(outIdx_);

    inBytes_ = 1;
    for (int i = 0; i < inputDims.nbDims; ++i) {
        inBytes_ *= inputDims.d[i];
    }
    inBytes_ *= sizeof(float);

    outBytes_ = 1;
    for (int i = 0; i < outputDims.nbDims; ++i) {
        outBytes_ *= outputDims.d[i];
    }
    outBytes_ *= sizeof(float);

    // Allocate memory for input and output buffers on the device
    CUDA_CHECK(cudaMalloc(&dIn_, inBytes_));
    CUDA_CHECK(cudaMalloc(&dOut_, outBytes_));

    // Create CUDA stream
    CUDA_CHECK(cudaStreamCreate(&stream_));
}

TrtRunner::~TrtRunner() {
    if (stream_) {
        cudaStreamDestroy(stream_);
    }
    if (dIn_) {
        cudaFree(dIn_);
    }
    if (dOut_) {
        cudaFree(dOut_);
    }
    if (context_) {
        context_->destroy();
    }
    if (engine_) {
        engine_->destroy();
    }
}

void TrtRunner::loadEngine(const std::string& enginePath) {
    // Read the serialized engine file into a buffer
    std::ifstream engineFile(enginePath, std::ios::binary);
    if (!engineFile) {
        throw std::runtime_error("Failed to open engine file: " + enginePath);
    }

    engineFile.seekg(0, std::ios::end);
    size_t size = engineFile.tellg();
    engineFile.seekg(0, std::ios::beg);
    std::vector<char> engineData(size);
    engineFile.read(engineData.data(), size);
    engineFile.close();

    // Create TensorRT runtime
    static TrtLogger logger;
    runtime_ = nvinfer1::createInferRuntime(logger);

    if (!runtime_) {
        throw std::runtime_error("Failed to create TensorRT runtime.");
    }

    // Deserialize the engine from the buffer
    engine_ = runtime_->deserializeCudaEngine(engineData.data(), size);
    if (!engine_) {
        throw std::runtime_error("Failed to deserialize engine.");
    }
}

void TrtRunner::infer(const float* inputCHW, float* outputCHW) {
    // Copy input data to device
    CUDA_CHECK(cudaMemcpyAsync(dIn_, inputCHW, inBytes_, cudaMemcpyHostToDevice, stream_));

    // Set up bindings for input and output
    void* bindings[2];
    bindings[inIdx_] = dIn_;
    bindings[outIdx_] = dOut_;

    // Perform inference
    bool success = context_->enqueueV2(bindings, stream_, nullptr);
    if (!success) {
        throw std::runtime_error("Inference failed.");
    }

    // Copy the output data back to host
    CUDA_CHECK(cudaMemcpyAsync(outputCHW, dOut_, outBytes_, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// C API functions
extern "C" TrtRunnerHandle trtRunnerCreate(const char* enginePath, const char* inputName, const char* outputName) {
    try {
        return new TrtRunner(enginePath, inputName, outputName);
    }
    catch (const std::exception& e) {
        std::cerr << "Error in creating TrtRunner: " << e.what() << std::endl;
        return nullptr;
    }
}

extern "C" void trtRunnerDestroy(TrtRunnerHandle handle) {
    if (handle) {
        delete static_cast<TrtRunner*>(handle);
    }
}

extern "C" void trtRunnerInfer(TrtRunnerHandle handle, const float* inputCHW, float* outputCHW) {
    if (handle) {
        static_cast<TrtRunner*>(handle)->infer(inputCHW, outputCHW);
    }
}