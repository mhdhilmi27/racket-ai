#ifndef CPPCNN_MODEL_CONFIG_H
#define CPPCNN_MODEL_CONFIG_H

#include <stdint.h>


// ============================================================
// 1. Input dimensions
// ============================================================

constexpr int WINDOW_SIZE = 200;

constexpr int INPUT_CHANNELS = 6;

constexpr int NUM_CLASSES = 4;

constexpr int INPUT_SIZE =
    WINDOW_SIZE * INPUT_CHANNELS;


// ============================================================
// 2. CNN architecture
// ============================================================

constexpr int CONV_FILTERS = 16;

constexpr int CONV_KERNEL_SIZE = 10;

constexpr int CONV_STRIDE = 4;

constexpr int POOL_SIZE = 2;

constexpr int DENSE_UNITS = 8;


// ============================================================
// 3. Derived output dimensions
// ============================================================

// Conv1D output: (48, 16)
constexpr int CONV_OUTPUT_LENGTH =
    (WINDOW_SIZE - CONV_KERNEL_SIZE)
    / CONV_STRIDE + 1;

// Average pooling output: (24, 16)
constexpr int POOL_OUTPUT_LENGTH =
    (CONV_OUTPUT_LENGTH - POOL_SIZE)
    / POOL_SIZE + 1;


// Total number of elements in each output tensor
constexpr int CONV_OUTPUT_SIZE =
    CONV_OUTPUT_LENGTH * CONV_FILTERS;

constexpr int POOL_OUTPUT_SIZE =
    POOL_OUTPUT_LENGTH * CONV_FILTERS;


// ============================================================
// 4. Number of parameters in each layer
// ============================================================

constexpr int CONV_W_SIZE =
    CONV_KERNEL_SIZE
    * INPUT_CHANNELS
    * CONV_FILTERS;

constexpr int CONV_B_SIZE =
    CONV_FILTERS;


constexpr int FC1_W_SIZE =
    CONV_FILTERS * DENSE_UNITS;

constexpr int FC1_B_SIZE =
    DENSE_UNITS;


constexpr int FC2_W_SIZE =
    DENSE_UNITS * NUM_CLASSES;

constexpr int FC2_B_SIZE =
    NUM_CLASSES;


// ============================================================
// 5. Parameter offsets
//
// All weights and biases are stored in one contiguous array.
// ============================================================

// Conv1D weights: 0
constexpr int CONV_W_OFFSET = 0;

// Conv1D biases: 960
constexpr int CONV_B_OFFSET =
    CONV_W_OFFSET + CONV_W_SIZE;


// Hidden dense weights: 976
constexpr int FC1_W_OFFSET =
    CONV_B_OFFSET + CONV_B_SIZE;

// Hidden dense biases: 1104
constexpr int FC1_B_OFFSET =
    FC1_W_OFFSET + FC1_W_SIZE;


// Output dense weights: 1112
constexpr int FC2_W_OFFSET =
    FC1_B_OFFSET + FC1_B_SIZE;

// Output dense biases: 1144
constexpr int FC2_B_OFFSET =
    FC2_W_OFFSET + FC2_W_SIZE;


// Total parameters: 1148
constexpr int NUM_PARAMS =
    FC2_B_OFFSET + FC2_B_SIZE;


// ============================================================
// 6. Training configuration
// ============================================================

constexpr int BATCH_SIZE = 8;

constexpr float LEARNING_RATE = 0.001f;

constexpr float L2_REG = 0.001f;

constexpr uint32_t RANDOM_STATE = 42;


// ============================================================
// 7. Adam configuration
// ============================================================

constexpr float ADAM_BETA1 = 0.9f;

constexpr float ADAM_BETA2 = 0.999f;

constexpr float ADAM_EPSILON = 1e-8f;


// ============================================================
// 8. Compile-time validation
// ============================================================

static_assert(
    CONV_OUTPUT_LENGTH > 0,
    "Invalid convolution output length"
);

static_assert(
    POOL_OUTPUT_LENGTH > 0,
    "Invalid pooling output length"
);

static_assert(
    NUM_PARAMS > 0,
    "Invalid parameter count"
);

#endif