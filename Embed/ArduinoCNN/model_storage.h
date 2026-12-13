#ifndef MODEL_STORAGE_H
#define MODEL_STORAGE_H

#include <Arduino.h>

// Save model and normalization parameters
bool save_model(
    const float* weights,
    const float* mean,
    const float* variance
);

// Restore model and normalization parameters
bool load_model(
    float* weights,
    float* mean,
    float* variance
);
bool erase_model();

#endif