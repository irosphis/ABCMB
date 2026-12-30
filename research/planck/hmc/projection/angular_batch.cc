ffi::Error run(CUstream stream, ffi::Buffer<fp,4> table, ffi::Buffer<fp,2> mult,
               ffi::Buffer<fp,3> powers, ffi::Buffer<fp,4> angles,
               ffi::ResultBuffer<fp,5> out) {
    const auto tiles=table.dimensions()[0], nl=table.dimensions()[2], width=table.dimensions()[3];
    const auto batch=powers.dimensions()[0];
    constexpr int span=@SPAN@, columns=@COLUMNS@, fold=@FOLD@;
    constexpr int factors=columns==1 ? 14 : 42, rows=columns==1 ? 1 : columns+2;
    if (batch<1 || batch>65535 || tiles<1 || tiles>65535 || nl<1 || nl>65536 ||
        width<1 || width*fold>256 || table.dimensions()[1]!=12 ||
        table.element_count()>INT32_MAX || powers.element_count()>INT32_MAX ||
        angles.element_count()>INT32_MAX || out->element_count()>INT32_MAX ||
        mult.dimensions()[0]!=nl || mult.dimensions()[1]!=12 ||
        powers.dimensions()[1]!=3*columns || powers.dimensions()[2]!=nl ||
        angles.dimensions()[0]!=batch || angles.dimensions()[1]!=tiles ||
        angles.dimensions()[2]!=factors || angles.dimensions()[3]!=width ||
        out->dimensions()[0]!=batch || out->dimensions()[1]!=tiles ||
        out->dimensions()[2]!=(nl+span-1)/span || out->dimensions()[3]!=4*rows ||
        out->dimensions()[4]!=width)
        return ffi::Error::InvalidArgument("Mismatched angular batch buffers");
    CUfunction fn;
    auto result=kernel(&fn);
    if (result.failure()) return result;
    auto a=table.typed_data(), b=mult.typed_data(), c=powers.typed_data();
    auto d=angles.typed_data(), e=out->typed_data();
    int n=nl, count=batch;
    void* args[]={&a,&b,&c,&d,&e,&n,&count};
    CUDA_CHECK(cuLaunchKernel(fn,(batch+fold-1)/fold,(nl+span-1)/span,tiles,
                              width,fold,1,0,stream,args,nullptr));
    return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    abcmb_call, run, (ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
        .Arg<ffi::Buffer<fp,4>>().Arg<ffi::Buffer<fp,2>>()
        .Arg<ffi::Buffer<fp,3>>().Arg<ffi::Buffer<fp,4>>()
        .Ret<ffi::Buffer<fp,5>>()));
