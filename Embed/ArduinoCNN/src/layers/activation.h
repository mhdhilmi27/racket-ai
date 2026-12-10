#ifndef CPPCNN_ACTIVATION_H
#define CPPCNN_ACTIVATION_H

// In-place ReLU forward propagation
void relu_forward(
    float* x,
    int size
);

// In-place ReLU backward propagation
void relu_backward(
    const float* activated,
    float* gradient,
    int size
);

#endif