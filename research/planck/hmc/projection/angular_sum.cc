ffi::Error run(CUstream stream, ffi::Buffer<fp,4> table, ffi::Buffer<fp,2> mult,
               ffi::Buffer<fp,2> powers, ffi::Buffer<fp,3> angles,
               ffi::ResultBuffer<fp,4> out) {
    const auto tiles=table.dimensions()[0], nl=table.dimensions()[2], width=table.dimensions()[3];
    constexpr int span=@SPAN@, columns=@COLUMNS@;
    constexpr int factors=columns==1 ? 14 : 42, rows=columns==1 ? 1 : columns+2;
    if (tiles < 1 || tiles > 65535 || nl < 1 || nl > 65536 || width < 1 || width > 256 ||
        table.dimensions()[1] != 12 || table.element_count() > INT32_MAX ||
        out->element_count() > INT32_MAX || angles.element_count() > INT32_MAX ||
        mult.dimensions()[0] != nl || mult.dimensions()[1] != 12 ||
        powers.dimensions()[0] != 3*columns || powers.dimensions()[1] != nl ||
        angles.dimensions()[0] != tiles || angles.dimensions()[1] != factors ||
        angles.dimensions()[2] != width || out->dimensions()[0] != tiles ||
        out->dimensions()[1] != (nl+span-1)/span || out->dimensions()[2] != 4*rows ||
        out->dimensions()[3] != width)
        return ffi::Error::InvalidArgument("Mismatched angular correlation buffers");
    CUfunction fn;
    auto result=kernel(&fn);
    if (result.failure()) return result;
    auto a=table.typed_data(), b=mult.typed_data(), c=powers.typed_data();
    auto d=angles.typed_data(), e=out->typed_data();
    int n=nl;
    void* args[] = {&a,&b,&c,&d,&e,&n};
    CUDA_CHECK(cuLaunchKernel(fn,(nl+span-1)/span,tiles,1,width,1,1,0,stream,args,nullptr));
    return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    abcmb_call, run, (ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
        .Arg<ffi::Buffer<fp,4>>().Arg<ffi::Buffer<fp,2>>()
        .Arg<ffi::Buffer<fp,2>>().Arg<ffi::Buffer<fp,3>>()
        .Ret<ffi::Buffer<fp,4>>()));
