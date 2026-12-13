#ifndef CONTINUAL_LEARNING_H
#define CONTINUAL_LEARNING_H

#include <Arduino.h>


// ============================================================
// 1. Continual learning configuration
// ============================================================

// Number of training epochs for each
// continual learning session.
constexpr uint16_t CONTINUAL_EPOCHS = 50;


// ============================================================
// 2. Continual learning interface
// ============================================================

// Train the current CNN using locally collected samples.
//
// Parameters:
//
// norm_mean:
//     Existing normalization mean.
//     Shape: (6,)
//
// norm_inv_std:
//     Existing inverse standard deviation.
//     Shape: (6,)
//
// batch_data:
//     Existing training input buffer.
//     Shape: (BATCH_SIZE, 200, 6)
//
// batch_labels:
//     Existing training label buffer.
//     Shape: (BATCH_SIZE,)
//
// Returns:
//
// true:
//     All continual learning epochs completed successfully.
//
// false:
//     Training could not start or a training batch failed.
//
// Important:
//
// - The CNN must already be initialized.
// - Data collection must be stopped before training.
// - Existing weights and Adam optimizer state are preserved
//   as the starting point for training.
// - Normalization statistics remain unchanged.
// - Model saving is handled by ArduinoCNN.ino.
// - Collected samples are not cleared here.

bool run_continual_learning(
    const float* norm_mean,
    const float* norm_inv_std,
    float* batch_data,
    uint8_t* batch_labels
);


#endif