#ifndef CPPCNN_CROSS_ENTROPY_H
#define CPPCNN_CROSS_ENTROPY_H

#include <cstdint>

void softmax_forward(
    const float* logits,
    float* probabilities,
    int num_classes
);

float softmax_cross_entropy(
    const float* logits,
    uint8_t label,
    float* probabilities,
    float* dlogits,
    int num_classes
);

#endif