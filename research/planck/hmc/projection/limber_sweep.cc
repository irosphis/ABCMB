ffi::Error run(CUstream stream, ffi::Buffer<fp,1> x, ffi::Buffer<fp,2> ell,
               ffi::Buffer<fp,3> nodes, ffi::Buffer<fp,4> fields, ffi::Buffer<fp,5> spline,
               ffi::Buffer<fp,4> high, ffi::ResultBuffer<fp,4> out) {
    constexpr int span=@SPAN@, rows=@ROWS@, width=128;
    const auto b=fields.dimensions()[0], nt=fields.dimensions()[2];
    const auto nx=x.dimensions()[0], nl=ell.dimensions()[0], nh=high.dimensions()[3];
    if (b<1 || b>65535 || nt<2 || nt>65535 || nx<4 || nh<2 || nl<1 ||
        ell.dimensions()[1]!=2 || fields.dimensions()[1]!=rows || fields.dimensions()[3]!=3 ||
        nodes.dimensions()[0]!=b || nodes.dimensions()[1]!=nh+1 || nodes.dimensions()[2]!=2 ||
        spline.dimensions()[0]!=b || spline.dimensions()[1]!=rows ||
        spline.dimensions()[2]!=nt || spline.dimensions()[3]!=nx || spline.dimensions()[4]!=2 ||
        high.dimensions()[0]!=b || high.dimensions()[1]!=rows || high.dimensions()[2]!=nt ||
        out->dimensions()[0]!=b || out->dimensions()[1]!=(nt+span-1)/span ||
        out->dimensions()[2]!=rows+1 || out->dimensions()[3]!=nl ||
        nodes.element_count()>INT32_MAX || spline.element_count()>INT32_MAX ||
        fields.element_count()>INT32_MAX || high.element_count()>INT32_MAX ||
        out->element_count()>INT32_MAX || ell.element_count()>INT32_MAX)
        return ffi::Error::InvalidArgument("Incompatible Limber moment buffers");

    CUfunction fn;
    auto result=kernel(&fn);
    if (result.failure()) return result;
    auto a=x.typed_data(), e=ell.typed_data(), k=nodes.typed_data(), f=fields.typed_data();
    auto s=spline.typed_data(), h=high.typed_data(), y=out->typed_data();
    int nt32=nt, nx32=nx, nh32=nh, nl32=nl;
    void* args[]={&a,&e,&k,&f,&s,&h,&y,&nt32,&nx32,&nh32,&nl32};
    CUDA_CHECK(cuLaunchKernel(fn,(nl+width-1)/width,(nt+span-1)/span,b,width,1,1,0,stream,args,nullptr));
    return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    abcmb_call, run, (ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
        .Arg<ffi::Buffer<fp,1>>().Arg<ffi::Buffer<fp,2>>()
        .Arg<ffi::Buffer<fp,3>>().Arg<ffi::Buffer<fp,4>>()
        .Arg<ffi::Buffer<fp,5>>().Arg<ffi::Buffer<fp,4>>()
        .Ret<ffi::Buffer<fp,4>>()));
