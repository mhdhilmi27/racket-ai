#ifndef CPPCNN_DENSE_H
#define CPPCNN_DENSE_H

// Forward propagation for one sample
void dense_forward(
    const float* x,
    const float* W,
    const float* b,
    float* y,
    int input_dim,
    int output_dim
);

// Backward propagation and gradient accumulation
void dense_backward(
    const float* x,
    const float* W,
    const float* dy,
    float* dx,
    float* dW,
    float* db,
    int input_dim,
    int output_dim
);

#endif