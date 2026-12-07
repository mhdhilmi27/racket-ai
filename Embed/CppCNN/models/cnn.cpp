#include "cnn.h"
#include "../src/model_config.h"

#include "../src/layers/dense.h"
#include "../src/layers/convolution.h"
#include "../src/layers/activation.h"
#include "../src/layers/pooling.h"

#include "../src/losses/cross_entropy.h"

#include <cmath>
#include <cstring>


// ============================================================
// Constructor
// ============================================================

CNN::CNN(
    float* weight_buffer,
    float* gradient_buffer
)
    : weights(weight_buffer),
      gradients(gradient_buffer),
      input_cache(nullptr)
{
}


// ============================================================
// Random number generator
//
// Small deterministic generator.
// Does not require Arduino or large random-number libraries.
// ============================================================

static float uniform_random(uint32_t& state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;

    // Convert upper 24 bits to [0, 1)
    return static_cast<float>(state >> 8)
        / 16777216.0f;
}


// ============================================================
// He-uniform kernel initialization
// ============================================================

void CNN::initialize_kernel(
    int offset,
    int count,
    int fan_in,
    uint32_t& random_state
)
{
    const float limit =
        sqrtf(6.0f / fan_in);

    for (int i = 0; i < count; i++)
    {
        float u =
            uniform_random(random_state);

        weights[offset + i] =
            (2.0f * u - 1.0f) * limit;
    }
}


// ============================================================
// Initialize model parameters
// ============================================================

void CNN::initialize_weights(uint32_t seed)
{
    uint32_t random_state =
        seed == 0 ? 1 : seed;


    // Initialize all parameters to zero
    // Biases will remain zero.

    std::memset(
        weights,
        0,
        NUM_PARAMS * sizeof(float)
    );


    // Conv1D kernel
    initialize_kernel(
        CONV_W_OFFSET,
        CONV_B_OFFSET - CONV_W_OFFSET,
        CONV_KERNEL_SIZE * INPUT_CHANNELS,
        random_state
    );


    // Hidden dense kernel
    initialize_kernel(
        FC1_W_OFFSET,
        FC1_B_OFFSET - FC1_W_OFFSET,
        CONV_FILTERS,
        random_state
    );


    // Output dense kernel
    initialize_kernel(
        FC2_W_OFFSET,
        FC2_B_OFFSET - FC2_W_OFFSET,
        DENSE_UNITS,
        random_state
    );

    zero_grad();
}


// ============================================================
// Forward propagation
// ============================================================

const float* CNN::forward(
    const float* input
)
{
    // Cache input pointer for backward propagation.
    // No additional copy of the IMU sample is created.

    input_cache = input;


    // ========================================================
    // 1. Conv1D
    //
    // (200, 6) -> (48, 16)
    // ========================================================

    conv1d_forward(
        input,

        weights + CONV_W_OFFSET,
        weights + CONV_B_OFFSET,

        conv_output,

        WINDOW_SIZE,
        INPUT_CHANNELS,
        CONV_FILTERS,
        CONV_KERNEL_SIZE,
        CONV_STRIDE
    );


    // ========================================================
    // 2. ReLU in place
    //
    // (48, 16) -> (48, 16)
    // ========================================================

    relu_forward(
        conv_output,
        CONV_OUTPUT_SIZE
    );


    // ========================================================
    // 3. Average pooling
    //
    // (48, 16) -> (24, 16)
    // ========================================================

    average_pool_forward(
        conv_output,
        pool_output,

        CONV_OUTPUT_LENGTH,
        CONV_FILTERS,
        POOL_SIZE
    );


    // ========================================================
    // 4. Global max pooling
    //
    // (24, 16) -> (16,)
    // ========================================================

    global_max_pool_forward(
        pool_output,
        global_output,
        max_indices,

        POOL_OUTPUT_LENGTH,
        CONV_FILTERS
    );


    // ========================================================
    // 5. Hidden dense layer
    //
    // (16,) -> (8,)
    // ========================================================

    dense_forward(
        global_output,

        weights + FC1_W_OFFSET,
        weights + FC1_B_OFFSET,

        dense_output,

        CONV_FILTERS,
        DENSE_UNITS
    );


    // ========================================================
    // 6. ReLU in place
    //
    // (8,) -> (8,)
    // ========================================================

    relu_forward(
        dense_output,
        DENSE_UNITS
    );


    // ========================================================
    // 7. Output dense layer
    //
    // (8,) -> (4,)
    // ========================================================

    dense_forward(
        dense_output,

        weights + FC2_W_OFFSET,
        weights + FC2_B_OFFSET,

        logits,

        DENSE_UNITS,
        NUM_CLASSES
    );


    // Return logits.
    // Softmax is handled separately by the loss function.

    return logits;
}


// ============================================================
// Backward propagation
// ============================================================

void CNN::backward_accumulate(
    const float* dlogits
)
{
    // ========================================================
    // 1. Output dense layer backward
    //
    // (4,) -> (8,)
    // ========================================================

    dense_backward(
        dense_output,

        weights + FC2_W_OFFSET,

        dlogits,
        ddense,

        gradients + FC2_W_OFFSET,
        gradients + FC2_B_OFFSET,

        DENSE_UNITS,
        NUM_CLASSES
    );


    // ========================================================
    // 2. Hidden ReLU backward
    //
    // (8,) -> (8,)
    // ========================================================

    relu_backward(
        dense_output,
        ddense,
        DENSE_UNITS
    );


    // ========================================================
    // 3. Hidden dense layer backward
    //
    // (8,) -> (16,)
    // ========================================================

    dense_backward(
        global_output,

        weights + FC1_W_OFFSET,

        ddense,
        dglobal,

        gradients + FC1_W_OFFSET,
        gradients + FC1_B_OFFSET,

        CONV_FILTERS,
        DENSE_UNITS
    );


    // ========================================================
    // 4. Global max pooling backward
    //
    // (16,) -> (24, 16)
    // ========================================================

    global_max_pool_backward(
        dglobal,
        max_indices,
        dpool,

        POOL_OUTPUT_LENGTH,
        CONV_FILTERS
    );


    // ========================================================
    // 5. Average pooling backward
    //
    // (24, 16) -> (48, 16)
    // ========================================================

    average_pool_backward(
        dpool,
        dconv,

        CONV_OUTPUT_LENGTH,
        CONV_FILTERS,
        POOL_SIZE
    );


    // ========================================================
    // 6. Convolution ReLU backward
    //
    // (48, 16) -> (48, 16)
    // ========================================================

    relu_backward(
        conv_output,
        dconv,
        CONV_OUTPUT_SIZE
    );


    // ========================================================
    // 7. Conv1D backward
    //
    // Only calculate parameter gradients.
    // Skip raw IMU input gradient.
    // ========================================================

    conv1d_backward(
        input_cache,

        weights + CONV_W_OFFSET,

        dconv,

        nullptr,

        gradients + CONV_W_OFFSET,
        gradients + CONV_B_OFFSET,

        WINDOW_SIZE,
        INPUT_CHANNELS,
        CONV_FILTERS,
        CONV_KERNEL_SIZE,
        CONV_STRIDE
    );
}


// ============================================================
// Reset accumulated parameter gradients
// ============================================================

void CNN::zero_grad()
{
    std::memset(
        gradients,
        0,
        NUM_PARAMS * sizeof(float)
    );
}


// ============================================================
// Scale accumulated gradients
// ============================================================

void CNN::scale_gradients(float scale)
{
    for (int i = 0; i < NUM_PARAMS; i++)
    {
        gradients[i] *= scale;
    }
}


// ============================================================
// Identify kernel parameters
//
// Biases are not regularized.
// ============================================================

static bool is_kernel_parameter(int index)
{
    return

        (index >= CONV_W_OFFSET &&
         index < CONV_B_OFFSET)

        ||

        (index >= FC1_W_OFFSET &&
         index < FC1_B_OFFSET)

        ||

        (index >= FC2_W_OFFSET &&
         index < FC2_B_OFFSET);
}


// ============================================================
// Calculate L2 regularization loss
// ============================================================

float CNN::regularization_loss(
    float lambda
) const
{
    float sum = 0.0f;

    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (is_kernel_parameter(i))
        {
            sum += weights[i] * weights[i];
        }
    }

    return lambda * sum;
}


// ============================================================
// Add L2 regularization gradients
// ============================================================

void CNN::add_regularization_gradients(
    float lambda
)
{
    const float scale = 2.0f * lambda;

    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (is_kernel_parameter(i))
        {
            gradients[i] +=
                scale * weights[i];
        }
    }
}


// ============================================================
// Inference
// ============================================================

void CNN::predict(
    const float* input,
    float* probabilities
)
{
    const float* output = forward(input);

    softmax_forward(
        output,
        probabilities,
        NUM_CLASSES
    );
}