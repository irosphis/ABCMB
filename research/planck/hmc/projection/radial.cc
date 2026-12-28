ffi::Error run(CUstream stream, ffi::Buffer<fp,5> fields, ffi::Buffer<fp,3> distances,
               ffi::Buffer<fp,1> waves, ffi::Buffer<fp,2> specs, ffi::Buffer<fp,3> table,
               ffi::ResultBuffer<fp,5> transfers) {
    constexpr int cols = @COLS@;
    const auto batch = fields.dimensions()[1];
    const auto nk = waves.dimensions()[0];
    const auto nt = fields.dimensions()[3];
    const auto nl = specs.dimensions()[0];
    const auto size = table.dimensions()[2];
    if (batch < 1 || nk < 1 || nt < 1 || nl < 1 || size < 4 ||
        batch > 4096 || nk > 65536 || nt > 65536 || nl > 65535 ||
        fields.element_count() > INT32_MAX || transfers->element_count() > INT32_MAX ||
        table.element_count() > INT32_MAX ||
        fields.dimensions()[0] != cols || fields.dimensions()[2] != 4 ||
        fields.dimensions()[4] != nk || distances.dimensions()[0] != cols ||
        distances.dimensions()[1] != batch || distances.dimensions()[2] != nt ||
        specs.dimensions()[1] != 8 || table.dimensions()[0] != nl ||
        table.dimensions()[1] != 3 || transfers->dimensions()[0] != cols ||
        transfers->dimensions()[1] != batch || transfers->dimensions()[2] != 2 ||
        transfers->dimensions()[3] != nl || transfers->dimensions()[4] != nk)
        return ffi::Error::InvalidArgument("Mismatched radial projection buffer shape");
    CUfunction fn;
    auto result = kernel(&fn);
    if (result.failure()) return result;
    auto a = fields.typed_data(), b = distances.typed_data(), c = waves.typed_data();
    auto d = specs.typed_data(), e = table.typed_data(), f = transfers->typed_data();
    int nb = batch, nw = nk, ns = nt, n = nl, m = size;
    void* args[] = {&a,&b,&c,&d,&e,&f,&nb,&nw,&ns,&n,&m};
    constexpr int threads = 128;
    CUDA_CHECK(cuLaunchKernel(fn, (nw+threads-1)/threads, n, nb, threads, 1, 1,
                              0, stream, args, nullptr));
    return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    abcmb_call, run, (ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
        .Arg<ffi::Buffer<fp,5>>().Arg<ffi::Buffer<fp,3>>().Arg<ffi::Buffer<fp,1>>()
        .Arg<ffi::Buffer<fp,2>>().Arg<ffi::Buffer<fp,3>>()
        .Ret<ffi::Buffer<fp,5>>()));
