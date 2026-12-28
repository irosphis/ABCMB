// Small JAX FFI binding for a statically specialized CUDA kernel.
// No CUDA address is embedded in XLA IR. Every launch uses XLA's stream.
#include <cuda.h>
#include <nvrtc.h>
#include <xla/ffi/api/ffi.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {
namespace ffi = xla::ffi;
constexpr auto fp = ffi::DataType::F64;
constexpr auto i32 = ffi::DataType::S32;
constexpr char source[] = R"ABCMBSRC(@KERNEL@)ABCMBSRC";

std::map<CUcontext, CUfunction> kernels;
std::mutex init_mutex;

#define CUDA_CHECK(call) do {                                         \
    const CUresult code = (call);                                      \
    if (code != CUDA_SUCCESS) {                                        \
        const char* message = nullptr;                                 \
        cuGetErrorString(code, &message);                              \
        return ffi::Error::Internal(std::string(#call) + " failed " +  \
            (message ? message : std::to_string(code)));               \
    }                                                                  \
} while (0)

ffi::Error kernel(CUfunction* fn) {
    CUcontext ctx;
    CUDA_CHECK(cuCtxGetCurrent(&ctx));
    if (!ctx) return ffi::Error::Internal("Missing CUDA context");
    std::lock_guard<std::mutex> lock(init_mutex);
    auto it = kernels.find(ctx);
    if (it != kernels.end()) {
        *fn = it->second;
        return ffi::Error::Success();
    }
    CUdevice device;
    int major, minor;
    CUDA_CHECK(cuCtxGetDevice(&device));
    CUDA_CHECK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    CUDA_CHECK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    std::string arch = "--gpu-architecture=sm_" + std::to_string(10*major + minor);
    const char* opts[] = {"--std=c++17", arch.c_str()};
    nvrtcProgram prog;
    nvrtcResult rc = nvrtcCreateProgram(&prog, source, "abcmb.cu", 0, nullptr, nullptr);
    if (rc != NVRTC_SUCCESS) return ffi::Error::Internal(nvrtcGetErrorString(rc));
    rc = nvrtcCompileProgram(prog, 2, opts);
    size_t len = 0;
    if (rc != NVRTC_SUCCESS) {
        nvrtcGetProgramLogSize(prog, &len);
        std::vector<char> log(len+1, 0);
        nvrtcGetProgramLog(prog, log.data());
        nvrtcDestroyProgram(&prog);
        return ffi::Error::Internal(std::string(nvrtcGetErrorString(rc)) + " " + log.data());
    }
    rc = nvrtcGetCUBINSize(prog, &len);
    std::vector<char> image(len);
    if (rc == NVRTC_SUCCESS) rc = nvrtcGetCUBIN(prog, image.data());
    nvrtcDestroyProgram(&prog);
    if (rc != NVRTC_SUCCESS) return ffi::Error::Internal(nvrtcGetErrorString(rc));
    CUmodule module;
    CUDA_CHECK(cuModuleLoadData(&module, image.data()));
    CUDA_CHECK(cuModuleGetFunction(fn, module, "@NAME@"));
    kernels.emplace(ctx, *fn);
    return ffi::Error::Success();
}

@BINDING@
