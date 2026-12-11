#include "trainer.h"

#include "../model_config.h"
#include "../models/cnn.h"
#include "../optimizers/adam.h"
#include "../losses/cross_entropy.h"

#include <cstring>
#include <cmath>
#include <cstddef>


// ============================================================
// 1. Persistent memory
// ============================================================

// Model weights: (NUM_PARAMS,)
static float weights[NUM_PARAMS];

// Accumulated parameter gradients: (NUM_PARAMS,)
static float gradients[NUM_PARAMS];

// Adam first moment: (NUM_PARAMS,)
static float adam_m[NUM_PARAMS];

// Adam second moment: (NUM_PARAMS,)
static float adam_v[NUM_PARAMS];


// ============================================================
// 2. Persistent model and optimizer
// ============================================================

static CNN model(
    weights,
    gradients
);

static Adam optimizer(
    adam_m,
    adam_v,
    NUM_PARAMS,
    LEARNING_RATE,
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPSILON
);

static bool initialized = false;


uint32_t get_optimizer_step()
{
    return optimizer.get_step();
}

    // ============================================================
    // Predict one sample
    // ============================================================

    bool predict_sample(
        const float* input,
        float* probabilities
    )
    {
        // Validate model and input
        if (!initialized ||
            input == nullptr ||
            probabilities == nullptr)
        {
            return false;
        }


        // --------------------------------------------------------
        // 1. Forward propagation
        //
        // input:  (200, 6)
        // logits: (4,)
        // --------------------------------------------------------

        const float* logits = model.forward(input);


        // --------------------------------------------------------
        // 2. Find maximum logit
        //
        // Used for numerically stable softmax
        // --------------------------------------------------------

        float max_logit = logits[0];

        for (int c = 0; c < NUM_CLASSES; c++)
        {
            if (!std::isfinite(logits[c]))
            {
                return false;
            }

            if (logits[c] > max_logit)
            {
                max_logit = logits[c];
            }
        }


        // --------------------------------------------------------
        // 3. Calculate exponentials
        // --------------------------------------------------------

        float sum_exp = 0.0f;

        for (int c = 0; c < NUM_CLASSES; c++)
        {
            probabilities[c] =
                std::exp(logits[c] - max_logit);

            sum_exp += probabilities[c];
        }


        if (!std::isfinite(sum_exp) ||
            sum_exp <= 0.0f)
        {
            return false;
        }


        // --------------------------------------------------------
        // 4. Normalize probabilities
        // --------------------------------------------------------

        const float inv_sum = 1.0f / sum_exp;

        for (int c = 0; c < NUM_CLASSES; c++)
        {
            probabilities[c] *= inv_sum;
        }


        return true;
    }


// ============================================================
// 3. Initialize training
// ============================================================

bool initialize_training(
    bool use_external_weights,
    const float* initial_weights,
    uint32_t num_params,
    uint32_t seed
)
{
    // ========================================================
    // 1. Initialize model weights
    // ========================================================

    if (use_external_weights)
    {
        // Validate external parameters
        if (initial_weights == nullptr ||
            num_params != NUM_PARAMS)
        {
            return false;
        }

        // Check numerical validity
        for (int i = 0; i < NUM_PARAMS; i++)
        {
            if (!std::isfinite(initial_weights[i]))
            {
                return false;
            }
        }

        // Copy server-provided model parameters
        std::memcpy(
            weights,
            initial_weights,
            sizeof(weights)
        );
    }
    else
    {
        // Use existing random weight initialization
        model.initialize_weights(seed);
    }

    // ========================================================
    // 2. Reset accumulated gradients
    // ========================================================

    model.zero_grad();

    // ========================================================
    // 3. Initialize Adam states
    // ========================================================

    optimizer.reset();

    // ========================================================
    // 4. Mark model as initialized
    // ========================================================

    initialized = true;

    return true;
}

// ============================================================
// 4. Train one batch
// ============================================================

TrainingResult train_batch(
    const float* batch_data,
    const uint8_t* batch_labels,
    uint16_t batch_size
)
{
    TrainingResult result = {};

    // --------------------------------------------------------
    // Validate inputs
    // --------------------------------------------------------

    if (!initialized ||
        batch_data == nullptr ||
        batch_labels == nullptr ||
        batch_size == 0)
    {
        return result;
    }

    for (uint16_t n = 0; n < batch_size; n++)
    {
        if (batch_labels[n] >= NUM_CLASSES)
        {
            return result;
        }
    }

    // --------------------------------------------------------
    // Reset accumulated gradients
    // --------------------------------------------------------

    memset(
        gradients,
        0,
        sizeof(gradients)
    );

    float ce_loss_sum = 0.0f;

    uint16_t correct = 0;

    // Output gradient for one sample: (NUM_CLASSES,)
    float dlogits[NUM_CLASSES];

    // Predicted probabilities: (NUM_CLASSES,)
    float probabilities[NUM_CLASSES];


    // ========================================================
    // 5. Process each sample independently
    // ========================================================

    for (uint16_t n = 0; n < batch_size; n++)
    {
        // Input batch: (B, 200, 6)
        //
        // Extract sample n: (200, 6)
        //
        // The data are stored contiguously in memory.

        const float* x =
            batch_data
            + static_cast<size_t>(n) * INPUT_SIZE;

        const uint8_t label = batch_labels[n];


        // ----------------------------------------------------
        // 5.1 Forward propagation
        // ----------------------------------------------------

        // logits: (NUM_CLASSES,)
        const float* logits = model.forward(x);


        // ----------------------------------------------------
        // 5.2 Softmax cross-entropy
        // ----------------------------------------------------

        // Calculate:
        //   probabilities
        //   cross-entropy loss
        //   gradient with respect to logits

        float sample_loss = softmax_cross_entropy(
            logits,
            label,
            probabilities,
            dlogits,
            NUM_CLASSES
        );

        if (!std::isfinite(sample_loss))
        {
            return result;
        }

        ce_loss_sum += sample_loss;


        // ----------------------------------------------------
        // 5.3 Calculate classification accuracy
        // ----------------------------------------------------

        uint8_t prediction = 0;

        for (int c = 1; c < NUM_CLASSES; c++)
        {
            if (logits[c] > logits[prediction])
            {
                prediction = c;
            }
        }

        if (prediction == label)
        {
            correct++;
        }


        // ----------------------------------------------------
        // 5.4 Backward propagation
        // ----------------------------------------------------

        // dlogits: (NUM_CLASSES,)
        //
        // Accumulate gradients directly into the persistent
        // gradients buffer.
        //
        // Do NOT update the weights here.

        model.backward_accumulate(dlogits);
    }


    // ========================================================
    // 6. Average batch gradients
    // ========================================================

    const float inv_batch_size =
        1.0f / static_cast<float>(batch_size);

    for (int i = 0; i < NUM_PARAMS; i++)
    {
        gradients[i] *= inv_batch_size;
    }


    // ========================================================
    // 7. L2 regularization
    // ========================================================

    // Calculate regularization loss before updating weights
    const float reg_loss =
        model.regularization_loss(L2_REG);

    // Add 2 * lambda * W to kernel gradients.
    // Bias gradients must not be regularized.

    model.add_regularization_gradients(L2_REG);


    // ========================================================
    // 8. Verify gradients
    // ========================================================

    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (!std::isfinite(gradients[i]))
        {
            return result;
        }
    }

    if (!std::isfinite(reg_loss) ||
        !std::isfinite(ce_loss_sum))
    {
        return result;
    }


    // ========================================================
    // 9. Adam parameter update
    // ========================================================

    optimizer.step(
        weights,
        gradients
    );


    // ========================================================
    // 10. Return training metrics
    // ========================================================

    result.ce_loss =
        ce_loss_sum * inv_batch_size;

    result.reg_loss =
        reg_loss;

    result.total_loss =
        result.ce_loss + result.reg_loss;

    result.accuracy =
        correct * inv_batch_size;

    result.success = true;

    return result;
}


// ============================================================
// 11. Export model parameters
// ============================================================

void get_model_weights(float* output)
{
    if (output != nullptr)
    {
        memcpy(
            output,
            weights,
            sizeof(weights)
        );
    }
}


// ============================================================
// 12. Import model parameters
// ============================================================

void set_model_weights(const float* input)
{
    if (input != nullptr)
    {
        memcpy(
            weights,
            input,
            sizeof(weights)
        );
    }
}


// ============================================================
// 13. Reset Adam
// ============================================================

void reset_optimizer()
{
    optimizer.reset();
}

// ============================================================
// Evaluate one batch without parameter updates
// ============================================================

TrainingResult evaluate_batch(
    const float* batch_data,
    const uint8_t* batch_labels,
    uint16_t batch_size,
    float* output_probabilities
)
{
    TrainingResult result = {};

    // Validate inputs
    if (!initialized ||
        batch_data == nullptr ||
        batch_labels == nullptr ||
        batch_size == 0)
    {
        return result;
    }

    float ce_sum = 0.0f;

    int correct = 0;

    float probabilities[NUM_CLASSES];

    // Required by the fused loss function,
    // but not used for backward propagation.
    float dlogits[NUM_CLASSES];


    // ========================================================
    // Evaluate each sample
    // ========================================================

    for (int n = 0; n < batch_size; n++)
    {
        const float* x =
            batch_data
            + static_cast<size_t>(n) * INPUT_SIZE;

        const uint8_t label = batch_labels[n];

        if (label >= NUM_CLASSES)
        {
            return result;
        }

        // Forward propagation
        const float* logits = model.forward(x);

        // Calculate cross-entropy
        float ce = softmax_cross_entropy(
            logits,
            label,
            probabilities,
            dlogits,
            NUM_CLASSES
        );

        if (!std::isfinite(ce))
        {
            return result;
        }

        if (output_probabilities != nullptr)
        {
            memcpy(output_probabilities + n * NUM_CLASSES,
                   probabilities, sizeof(probabilities));
        }

        ce_sum += ce;


        // Classification accuracy
        int prediction = 0;

        for (int c = 1; c < NUM_CLASSES; c++)
        {
            if (logits[c] > logits[prediction])
            {
                prediction = c;
            }
        }

        if (prediction == label)
        {
            correct++;
        }
    }



    // ========================================================
    // Calculate evaluation metrics
    // ========================================================

    result.ce_loss =
        ce_sum / batch_size;

    result.reg_loss =
        model.regularization_loss(L2_REG);

    result.total_loss =
        result.ce_loss + result.reg_loss;

    result.accuracy =
        static_cast<float>(correct) / batch_size;

    result.success =
        std::isfinite(result.total_loss);

    return result;

    
}
