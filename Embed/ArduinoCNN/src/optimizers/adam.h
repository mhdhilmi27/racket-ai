#ifndef CPPCNN_ADAM_H
#define CPPCNN_ADAM_H

#include <cstdint>


class Adam
{
private:

    float* m;
    float* v;

    int num_params;

    float learning_rate;
    float beta1;
    float beta2;
    float epsilon;

    uint32_t t;

    float beta1_power;
    float beta2_power;


public:

    Adam(
        float* m_buffer,
        float* v_buffer,
        int num_params,
        float learning_rate = 0.001f,
        float beta1 = 0.9f,
        float beta2 = 0.999f,
        float epsilon = 1e-8f
    );

    void step(
        float* weights,
        const float* gradients
    );

    void reset();

    uint32_t get_step() const;
};

#endif