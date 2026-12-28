// Small JAX FFI binding for a statically specialized scalar solver.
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
constexpr int columns = @COLUMNS@, rows = @ROWS@, keep = @KEEP@;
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
    CUDA_CHECK(cuModuleGetFunction(fn, module, "evolve"));
    kernels.emplace(ctx, *fn);
    return ffi::Error::Success();
}

ffi::Error run(CUstream stream, ffi::Buffer<fp,4> table, ffi::Buffer<fp,3> start,
               ffi::Buffer<fp,3> cut, ffi::Buffer<fp,4> y, ffi::Buffer<fp,3> times,
               ffi::Buffer<fp,1> wave, ffi::ResultBuffer<fp,5> out,
               ffi::ResultBuffer<i32,3> status) {
    const auto batch = start.dimensions()[1];
    const auto width = wave.dimensions()[0];
    const auto samples = times.dimensions()[2];
    if (batch < 1 || width < 1 || samples < 1 ||
        batch > 4096 || width > 8192 || samples > 8192 ||
        table.element_count() > INT32_MAX || out->element_count() > INT32_MAX ||
        table.dimensions()[0] != columns || table.dimensions()[1] != batch ||
        table.dimensions()[2] != rows || table.dimensions()[3] != 64 ||
        start.dimensions()[0] != columns || start.dimensions()[2] != width ||
        cut.element_count() != start.element_count() ||
        y.element_count() != start.element_count()*103 ||
        times.dimensions()[0] != columns || times.dimensions()[1] != batch ||
        out->element_count() != start.element_count()*samples*keep ||
        status->element_count() != 4*batch*width)
        return ffi::Error::InvalidArgument("Mismatched scalar solver buffer shape");
    CUfunction fn;
    auto result = kernel(&fn);
    if (result.failure()) return result;
    auto a = table.typed_data(), b = start.typed_data(), c = cut.typed_data();
    auto d = y.typed_data(), e = times.typed_data(), f = wave.typed_data();
    auto g = out->typed_data();
    auto h = status->typed_data();
    int w = width, n = rows, s = samples;
    void* args[] = {&a,&b,&c,&d,&e,&f,&g,&h,&w,&n,&s};
    CUDA_CHECK(cuLaunchKernel(fn, batch*width, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
    return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    abcmb_evolve, run, (ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
        .Arg<ffi::Buffer<fp,4>>().Arg<ffi::Buffer<fp,3>>().Arg<ffi::Buffer<fp,3>>()
        .Arg<ffi::Buffer<fp,4>>().Arg<ffi::Buffer<fp,3>>().Arg<ffi::Buffer<fp,1>>()
        .Ret<ffi::Buffer<fp,5>>().Ret<ffi::Buffer<i32,3>>()));
