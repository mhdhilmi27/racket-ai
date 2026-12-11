#ifndef CPPCNN_TRAINER_H
#define CPPCNN_TRAINER_H

#include <stdint.h>


struct TrainingResult
{
    float ce_loss;
    float reg_loss;
    float total_loss;
    float accuracy;

    bool success;
};


// Initialize model and optimizer
bool initialize_training(
    bool use_external_weights = false,
    const float* initial_weights = nullptr,
    uint32_t num_params = 0,
    uint32_t seed = 42
);


// Perform one batch training iteration
TrainingResult train_batch(
    const float* batch_data,
    const uint8_t* batch_labels,
    uint16_t batch_size
);


// Evaluate without updates. Optional output has batch_size * NUM_CLASSES floats.
TrainingResult evaluate_batch(
    const float* batch_data,
    const uint8_t* batch_labels,
    uint16_t batch_size,
    float* output_probabilities = nullptr
);


// Export model parameters
void get_model_weights(float* output);


// Import model parameters
void set_model_weights(const float* input);


// Reset Adam optimizer
void reset_optimizer();


// Get the number of Adam updates
uint32_t get_optimizer_step();

// Predict a single normalized IMU window.
//
// input:         (WINDOW_SIZE, INPUT_CHANNELS)
// probabilities: (NUM_CLASSES,)
//
// No backward propagation or parameter update.
bool predict_sample(
    const float* input,
    float* probabilities
);

#endif
