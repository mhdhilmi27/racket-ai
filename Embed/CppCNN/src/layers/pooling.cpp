#include "pooling.h"
#include <cstring>


// ============================================================
// Average pooling forward
// ============================================================

void average_pool_forward(
    const float* x,
    float* y,
    int input_length,
    int channels,
    int pool_size
)
{
    // x: (T, C)
    // y: (Q, C)

    const int Q =
        (input_length - pool_size)
        / pool_size + 1;

    const float inv_pool =
        1.0f / pool_size;

    for (int t = 0; t < Q; t++)
    {
        int start = t * pool_size;

        for (int c = 0; c < channels; c++)
        {
            float sum = 0.0f;

            for (int k = 0; k < pool_size; k++)
            {
                int index =
                    (start + k) * channels + c;

                sum += x[index];
            }

            y[t * channels + c] =
                sum * inv_pool;
        }
    }
}


// ============================================================
// Average pooling backward
// ============================================================

void average_pool_backward(
    const float* dy,
    float* dx,
    int input_length,
    int channels,
    int pool_size
)
{
    // dy: (Q, C)
    // dx: (T, C)

    const int Q =
        (input_length - pool_size)
        / pool_size + 1;

    const float inv_pool =
        1.0f / pool_size;


    // Clear the input gradient, including unused
    // elements at the end of the sequence.

    std::memset(
        dx,
        0,
        input_length * channels * sizeof(float)
    );


    for (int t = 0; t < Q; t++)
    {
        int start = t * pool_size;

        for (int c = 0; c < channels; c++)
        {
            float g =
                dy[t * channels + c]
                * inv_pool;

            for (int k = 0; k < pool_size; k++)
            {
                int index =
                    (start + k) * channels + c;

                dx[index] += g;
            }
        }
    }
}


// ============================================================
// Global max pooling forward
// ============================================================

void global_max_pool_forward(
    const float* x,
    float* y,
    uint16_t* max_indices,
    int input_length,
    int channels
)
{
    // x: (T, C)
    // y: (C,)
    // max_indices: (C,)

    for (int c = 0; c < channels; c++)
    {
        float max_value = x[c];

        uint16_t max_index = 0;

        for (int t = 1; t < input_length; t++)
        {
            float value =
                x[t * channels + c];

            if (value > max_value)
            {
                max_value = value;
                max_index = t;
            }
        }

        y[c] = max_value;

        // Save the temporal index for backpropagation
        max_indices[c] = max_index;
    }
}


// ============================================================
// Global max pooling backward
// ============================================================

void global_max_pool_backward(
    const float* dy,
    const uint16_t* max_indices,
    float* dx,
    int input_length,
    int channels
)
{
    // dy: (C,)
    // dx: (T, C)

    std::memset(
        dx,
        0,
        input_length * channels * sizeof(float)
    );


    for (int c = 0; c < channels; c++)
    {
        int t = max_indices[c];

        int index = t * channels + c;

        dx[index] = dy[c];
    }
}