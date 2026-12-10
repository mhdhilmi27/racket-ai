#ifndef CPPCNN_POOLING_H
#define CPPCNN_POOLING_H

#include <cstdint>


// ============================================================
// Average pooling
// ============================================================

void average_pool_forward(
    const float* x,
    float* y,
    int input_length,
    int channels,
    int pool_size
);

void average_pool_backward(
    const float* dy,
    float* dx,
    int input_length,
    int channels,
    int pool_size
);


// ============================================================
// Global max pooling
// ============================================================

void global_max_pool_forward(
    const float* x,
    float* y,
    uint16_t* max_indices,
    int input_length,
    int channels
);

void global_max_pool_backward(
    const float* dy,
    const uint16_t* max_indices,
    float* dx,
    int input_length,
    int channels
);

#endif