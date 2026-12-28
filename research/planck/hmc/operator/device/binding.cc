constexpr int columns = @COLUMNS@, rows = @ROWS@, keep = @KEEP@;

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
    abcmb_call, run, (ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
        .Arg<ffi::Buffer<fp,4>>().Arg<ffi::Buffer<fp,3>>().Arg<ffi::Buffer<fp,3>>()
        .Arg<ffi::Buffer<fp,4>>().Arg<ffi::Buffer<fp,3>>().Arg<ffi::Buffer<fp,1>>()
        .Ret<ffi::Buffer<fp,5>>().Ret<ffi::Buffer<i32,3>>()));
