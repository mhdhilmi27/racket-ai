#include "dense.h"


void dense_forward(
    const float* x,
    const float* W,
    const float* b,
    float* y,
    int input_dim,
    int output_dim
)
{
    // x: (D,)
    // W: (D, M)
    // b: (M,)
    // y: (M,)

    for (int j = 0; j < output_dim; j++)
    {
        float sum = b[j];

        for (int i = 0; i < input_dim; i++)
        {
            // W[i][j]
            int index = i * output_dim + j;

            sum += x[i] * W[index];
        }

        y[j] = sum;
    }
}


void dense_backward(
    const float* x,
    const float* W,
    const float* dy,
    float* dx,
    float* dW,
    float* db,
    int input_dim,
    int output_dim
)
{
    // x:  (D,)
    // W:  (D, M)
    // dy: (M,)
    // dx: (D,)
    // dW: (D, M)
    // db: (M,)


    // ========================================================
    // 1. Accumulate bias gradients
    // ========================================================

    for (int j = 0; j < output_dim; j++)
    {
        db[j] += dy[j];
    }


    // ========================================================
    // 2. Accumulate weight gradients
    // ========================================================

    for (int i = 0; i < input_dim; i++)
    {
        for (int j = 0; j < output_dim; j++)
        {
            int index = i * output_dim + j;

            dW[index] += x[i] * dy[j];
        }
    }


    // ========================================================
    // 3. Calculate input gradient
    // ========================================================

    if (dx != nullptr)
    {
        for (int i = 0; i < input_dim; i++)
        {
            float sum = 0.0f;

            for (int j = 0; j < output_dim; j++)
            {
                int index = i * output_dim + j;

                sum += W[index] * dy[j];
            }

            dx[i] = sum;
        }
    }
}