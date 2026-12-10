#include "cross_entropy.h"
#include <cmath>


// ============================================================
// Softmax forward for inference
// ============================================================

void softmax_forward(
    const float* logits,
    float* probabilities,
    int num_classes
)
{
    float max_logit = logits[0];

    for (int i = 1; i < num_classes; i++)
    {
        if (logits[i] > max_logit)
        {
            max_logit = logits[i];
        }
    }

    float sum_exp = 0.0f;

    for (int i = 0; i < num_classes; i++)
    {
        probabilities[i] =
            expf(logits[i] - max_logit);

        sum_exp += probabilities[i];
    }

    for (int i = 0; i < num_classes; i++)
    {
        probabilities[i] /= sum_exp;
    }
}


// ============================================================
// Fused softmax and cross-entropy
// ============================================================

float softmax_cross_entropy(
    const float* logits,
    uint8_t label,
    float* probabilities,
    float* dlogits,
    int num_classes
)
{
    // logits:        (M,)
    // probabilities: (M,)
    // dlogits:       (M,)


    // Find maximum logit
    float max_logit = logits[0];

    for (int i = 1; i < num_classes; i++)
    {
        if (logits[i] > max_logit)
        {
            max_logit = logits[i];
        }
    }


    // Calculate shifted exponential values
    float sum_exp = 0.0f;

    for (int i = 0; i < num_classes; i++)
    {
        probabilities[i] =
            expf(logits[i] - max_logit);

        sum_exp += probabilities[i];
    }


    // Calculate softmax probabilities
    for (int i = 0; i < num_classes; i++)
    {
        probabilities[i] /= sum_exp;
    }


    // Numerically stable cross-entropy
    float loss =
        max_logit - logits[label]
        + logf(sum_exp);


    // Calculate gradient with respect to logits
    for (int i = 0; i < num_classes; i++)
    {
        dlogits[i] = probabilities[i];
    }

    dlogits[label] -= 1.0f;

    return loss;
}