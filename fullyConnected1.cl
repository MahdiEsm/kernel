#include "FGPUlib.c"

// Hardcoded fullyConnected kernel for:
// INPUT_SIZE  = 256
// OUTPUT_SIZE = 120

__kernel void fullyConnected(
    const __global float *input,
    __global float *output,
    __global float *weights,
    __global float *biases)
{
    const int INPUT_SIZE  = 256;
    const int OUTPUT_SIZE = 120;

    int output_node = get_global_id(0);

    if (output_node >= OUTPUT_SIZE) return;

    float res = 0.0f;

    for (int j = 0; j < INPUT_SIZE; j++) {
        res += input[j] * weights[output_node * INPUT_SIZE + j];
    }

    res += biases[output_node];

    output[output_node] = res;
}
