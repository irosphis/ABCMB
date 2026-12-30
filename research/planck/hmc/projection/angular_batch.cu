// The FFI batch dimension enumerates independent cosmologies. A thread
// still reduces the original multipole interval in its original order.
// All rows of one tile read exactly the same Wigner and multipole tables.
__device__ __forceinline__ void batch_piece(
    const double* table, const double* multipoles, const double* powers,
    const double* angles, double* partials, int nl, int tiles, int width,
    int row, int tile, int group, int lane
) {
    const int count=(nl+SPAN-1)/SPAN;
    const int start=group*SPAN, end=start+SPAN<nl ? start+SPAN : nl;
    const int target=row*tiles+tile;
    piece(table+tile*12*nl*width, multipoles, powers+row*3*COLUMNS*nl,
          angles+target*FACTORS*width, partials+(target*count+group)*ROWS*4*width,
          start,end,nl,width,lane);
}

#ifndef HOST_CHECK
extern "C" __global__ void angular_batch(
    const double* __restrict__ table, const double* __restrict__ multipoles,
    const double* __restrict__ powers, const double* __restrict__ angles,
    double* __restrict__ partials, int nl, int batch
) {
    const int row=blockIdx.x*blockDim.y+threadIdx.y;
    if (row>=batch) return;
    batch_piece(table,multipoles,powers,angles,partials,nl,gridDim.z,blockDim.x,
                row,blockIdx.z,blockIdx.y,threadIdx.x);
}
#endif
