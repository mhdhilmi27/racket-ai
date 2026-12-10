#include "adam.h"

#include <cmath>
#include <cstring>


Adam::Adam(
    float* m_buffer,
    float* v_buffer,
    int num_params,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon
)
    : m(m_buffer),
      v(v_buffer),
      num_params(num_params),
      learning_rate(learning_rate),
      beta1(beta1),
      beta2(beta2),
      epsilon(epsilon)
{
    reset();
}


// ============================================================
// Reset optimizer
// ============================================================

void Adam::reset()
{
    t = 0;

    beta1_power = 1.0f;
    beta2_power = 1.0f;

    std::memset(
        m,
        0,
        num_params * sizeof(float)
    );

    std::memset(
        v,
        0,
        num_params * sizeof(float)
    );
}


// ============================================================
// Perform one Adam update
// ============================================================

void Adam::step(
    float* weights,
    const float* gradients
)
{
    // Increase only once per mini-batch
    t++;

    beta1_power *= beta1;
    beta2_power *= beta2;

    const float correction1 =
        1.0f - beta1_power;

    const float correction2 =
        1.0f - beta2_power;


    for (int i = 0; i < num_params; i++)
    {
        const float g = gradients[i];


        // First moment
        m[i] =
            beta1 * m[i]
            + (1.0f - beta1) * g;


        // Second moment
        v[i] =
            beta2 * v[i]
            + (1.0f - beta2) * g * g;


        // Bias correction
        const float m_hat =
            m[i] / correction1;

        const float v_hat =
            v[i] / correction2;


        // Parameter update
        weights[i] -=
            learning_rate * m_hat
            / (sqrtf(v_hat) + epsilon);
    }
}


uint32_t Adam::get_step() const
{
    return t;
}