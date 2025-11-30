#include "FGPUlib.c"

// Hardcoded relu kernel for:
// IMAGE_WIDTH  = 24
// IMAGE_HEIGHT = 24
// CHANNELS     = 6

__kernel void relu(
    __global const float *input,   // [N][C][H*W] (c-major, x-fast)
    __global float *output         // [N][C][H*W] (c-major, x-fast)
){
    // Hard-coded parameters
    const int IMAGE_WIDTH  = 24;
    const int IMAGE_HEIGHT = 24;
    const int CHANNELS     = 6;

    const int pix_flat = get_global_id(0);
    const int c        = get_global_id(1);
    const int n        = get_global_id(2);
    const int image_size = IMAGE_WIDTH * IMAGE_HEIGHT;
    const int C = CHANNELS;
    const int N = get_global_size(2);   // batch still determined by NDRange

    if ((uint)pix_flat >= (uint)image_size ||
        (uint)c >= (uint)C ||
        (uint)n >= (uint)N)
        return;

    const int idx = (n * C + c) * image_size + pix_flat;
    output[idx] = input[idx] > 0.0f ? input[idx] : 0.0f;
}
