#ifndef CPPCNN_CNN_H
#define CPPCNN_CNN_H

#include "../src/model_config.h"


class CNN
{
private:

    // ========================================================
    // Parameter buffers
    //
    // These are provided externally by the trainer.
    // ========================================================

    float* weights;
    float* gradients;


    // ========================================================
    // Forward activation buffers
    // ========================================================

    // Pointer to current input sample
    const float* input_cache;

    // Conv1D + ReLU: (48, 16)
    float conv_output[CONV_OUTPUT_SIZE];

    // Average pooling: (24, 16)
    float pool_output[POOL_OUTPUT_SIZE];

    // Global max pooling: (16,)
    float global_output[CONV_FILTERS];

    // Global max pooling indices: (16,)
    uint16_t max_indices[CONV_FILTERS];

    // Hidden dense + ReLU: (8,)
    float dense_output[DENSE_UNITS];

    // Output dense logits: (4,)
    float logits[NUM_CLASSES];


    // ========================================================
    // Backward buffers
    // ========================================================

    // Gradient of hidden dense output
    float ddense[DENSE_UNITS];

    // Gradient of global pooling output
    float dglobal[CONV_FILTERS];

    // Gradient of average pooling output
    float dpool[POOL_OUTPUT_SIZE];

    // Gradient of convolution output
    float dconv[CONV_OUTPUT_SIZE];


    // ========================================================
    // Initialization helper
    // ========================================================

    void initialize_kernel(
        int offset,
        int count,
        int fan_in,
        uint32_t& random_state
    );


public:

    CNN(
        float* weight_buffer,
        float* gradient_buffer
    );

    void initialize_weights(
        uint32_t seed = RANDOM_STATE
    );

    const float* forward(
        const float* input
    );

    void backward_accumulate(
        const float* dlogits
    );

    void zero_grad();

    void scale_gradients(float scale);

    float regularization_loss(
        float lambda
    ) const;

    void add_regularization_gradients(
        float lambda
    );

    void predict(
        const float* input,
        float* probabilities
    );
};

#endif