#ifndef CPPCNN_CONVOLUTION_H
#define CPPCNN_CONVOLUTION_H


void conv1d_forward(
    const float* x,
    const float* W,
    const float* b,
    float* y,
    int input_length,
    int input_channels,
    int filters,
    int kernel_size,
    int stride
);

void conv1d_backward(
    const float* x,
    const float* W,
    const float* dy,
    float* dx,
    float* dW,
    float* db,
    int input_length,
    int input_channels,
    int filters,
    int kernel_size,
    int stride
);

#endif