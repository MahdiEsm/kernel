#include "FGPUlib.c"

// Hardcoded convolution kernel for:
// IN_CHANNELS = 6
// OUT_CHANNELS = 16
// FILTER_WIDTH = 5
// STRIDE = 1
// PADDING = 0

__kernel void conv2(
    __global const int8_t  *input,   // Input feature map
    __global const int8_t  *filter,  // [16][6][5][5]
    __global const int32_t *bias,    // [16]
    __global       int32_t *output,  // Output tensor
    const int IMAGE_WIDTH,
    const int IMAGE_HEIGHT
){
    const int pix_flat = get_global_id(0);  // Output pixel index (flattened)
    const int oc       = get_global_id(1);  // Output channel
    const int n        = get_global_id(2);  // Batch index

    const int image_size = IMAGE_WIDTH * IMAGE_HEIGHT;

    const int OUT_CHANNELS = 16;
    const int IN_CHANNELS  = 6;
    const int FILTER_WIDTH = 5;
    const int STRIDE = 1;
    const int PADDING = 0;

    if ((uint)pix_flat >= (uint)image_size ||
        (uint)oc       >= (uint)OUT_CHANNELS)
        return;

    // Convert flattened pixel index to (x, y)
    int ox = pix_flat % IMAGE_WIDTH;
    int oy = pix_flat / IMAGE_WIDTH;

    int32_t sum = 0;

    // Apply convolution for IN_CHANNELS = 6
    for (int ic = 0; ic < IN_CHANNELS; ic++) {
        for (int ky = 0; ky < FILTER_WIDTH; ky++) {
            for (int kx = 0; kx < FILTER_WIDTH; kx++) {
                int ix = ox * STRIDE + kx - PADDING;
                int iy = oy * STRIDE + ky - PADDING;

                if (ix < 0 || iy < 0 || ix >= IMAGE_WIDTH || iy >= IMAGE_HEIGHT)
                    continue;

                int in_idx = ((n * IN_CHANNELS + ic) * IMAGE_HEIGHT + iy) * IMAGE_WIDTH + ix;
                int w_idx  = ((oc * IN_CHANNELS + ic) * FILTER_WIDTH + ky) * FILTER_WIDTH + kx;

                sum += (int32_t)input[in_idx] * (int32_t)filter[w_idx];
            }
        }
    }

    sum += bias[oc];

    const int out_idx = (n * OUT_CHANNELS + oc) * image_size + pix_flat;
    output[out_idx] = sum;
}
