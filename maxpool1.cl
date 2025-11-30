#include "FGPUlib.c"

__kernel void maxPool(const __global float * input, __global float * output) {
    
    // Hardcoded parameters based on: maxpool((int32_t*)&conv1, (int32_t*)&pooling1, 24, 24, 6, 2, 2);
    int image_size = 24;        // Input image size
    int window_dim = 2;         // Window dimension
    int stride = 2;             // Stride
    int num_channels = 6;       // Number of channels
    
    // Calculate output size
    int output_size = (image_size - window_dim) / stride + 1;  // (24-2)/2 + 1 = 12
    
    int column = get_global_id(1);
    int row = get_global_id(0);
    int image_index = get_global_id(2);
    
    int input_image_size = image_size * image_size;    // 24*24 = 576
    int output_image_size = output_size * output_size; // 12*12 = 144
    
    // Calculate starting position in input
    int currPixel = image_index * input_image_size + 
                   (image_size * (column * stride)) + 
                   (row * stride);
    
    float res = input[currPixel];
    
    for (int i = 0; i < window_dim; i++) {
        for (int j = 0; j < window_dim; j++) {
            int current_index = (image_size * i) + currPixel + j;
            if (input[current_index] > res) {
                res = input[current_index];
            }
        }
    }
    
    int output_index = (image_index * output_image_size) + 
                      (column * output_size) + 
                      row;
    output[output_index] = res;
}