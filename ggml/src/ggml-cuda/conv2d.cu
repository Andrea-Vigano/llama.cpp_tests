#include "conv2d.cuh"
#include "ggml.h"

__global__ void conv2d(
    const float * __restrict__ input,
    const float * __restrict__ kernel,
    float * __restrict__       output,
    const int                  in_w,
    const int                  in_h,
    const int                  kernel_w,
    const int                  kernel_h,
    // Assumes output is correctly sized
    const int                  out_w,
    const int                  out_h,
    const int                  c_in,
    const int                  c_out,
    const int                  stride,
    const int                  batches
) {
    const int global_index = blockIdx.x * blockDim.x + threadIdx.x;

    const int total_output_elements = out_w * out_h * c_out * batches;

    if (global_index >= total_output_elements) return;

    // Output is (batch, c_out, out_h, out_w)
    const int out_x_index = global_index % out_w;
    const int out_y_index = (global_index / out_w) % out_h;
    const int c_out_index     = (global_index / (out_w * out_h)) % c_out;
    // Batch index is the same for input and output for a given thread
    const int batch_index     = global_index / (out_w * out_h * c_out);

    float sum = 0.0f;
    int input_start_x = out_x_index * stride;
    int input_start_y = out_y_index * stride;
    int in_y_index, in_x_index;
    int in_index, kernel_index;

    for (int c_in_index = 0; c_in_index < c_in; ++c_in_index) {
        for (int kernel_y_index = 0; kernel_y_index < kernel_h; ++kernel_y_index) {
            in_y_index = input_start_y + kernel_y_index;
            // 0-Padding is handled by not summing invalid accesses
            if (in_y_index < 0 || in_y_index >= in_h) continue;

            for (int kernel_x_index = 0; kernel_x_index < kernel_w; ++kernel_x_index) {
                in_x_index = input_start_x + kernel_x_index;
                if (in_x_index < 0 || in_x_index >= in_w) continue;

                in_index = (in_w * in_h * c_in) * batch_index + (in_w * in_h) * c_in + in_w * in_y_index + in_x_index;
                kernel_index = 
                    (kernel_w * kernel_h * c_out) * c_in_index + (kernel_w * kernel_h) * c_out_index + 
                    kernel_w * kernel_y_index + kernel_x_index;

                sum += input[in_index] * kernel[kernel_index];
            }
        }
    }

    output[global_index] = sum;
}

void ggml_cuda_conv2d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kernel_tensor = dst->src[0];
    const ggml_tensor * input_tensor  = dst->src[1];

    GGML_ASSERT(kernel_tensor->type == GGML_TYPE_F32 && input_tensor->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const float * input  = (const float *) input_tensor->data;
    float *       output = (float *) dst->data;
    const float * kernel = (const float *) kernel_tensor->data;

    const int input_w      = input_tensor->ne[0];
    const int input_h      = input_tensor->ne[1];
    const int output_w     = dst->ne[0];
    const int output_h     = dst->ne[1];
    const int channels_in  = input_tensor->ne[2];
    const int channels_out = kernel_tensor->ne[2];
    const int kernel_w     = kernel_tensor->ne[0];
    const int kernel_h     = kernel_tensor->ne[1];
    const int stride       = dst->op_params[0];
    const int batches      = input_tensor->ne[3];

    GGML_ASSERT(channels_in == kernel_tensor->ne[3]);
    GGML_ASSERT(channels_out == dst->ne[3]);
    GGML_ASSERT(stride > 0);

    cudaStream_t st = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(input_tensor));
    GGML_ASSERT(ggml_is_contiguous(kernel_tensor));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int total  = (output_w * output_h * channels_out * batches);
    const int blocks = (total + CUDA_CONV2D_BLOCK_SIZE - 1) / CUDA_CONV2D_BLOCK_SIZE;

    conv2d<<<blocks, CUDA_CONV2D_BLOCK_SIZE, 0, st>>>(
        input, kernel, output,
        input_w, input_h,
        kernel_w, kernel_h,
        output_w, output_h,
        channels_in, channels_out,
        stride, batches
    );
}