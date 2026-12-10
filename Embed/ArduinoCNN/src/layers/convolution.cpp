#include "convolution.h"
#include <cstring>


void conv1d_forward(
    const float* x,
    const float* W,
    const float* b,
    float* y,
    int input_length,
    int input_channels,
    int filters,
    int kernel_size,
    int stride
)
{
    // x: (T, C)
    // W: (K, C, F)
    // b: (F,)
    // y: (Q, F)

    const int Q =
        (input_length - kernel_size)
        / stride + 1;


    // Loop over temporal output positions
    for (int t = 0; t < Q; t++)
    {
        const int start = t * stride;

        // Loop over output filters
        for (int f = 0; f < filters; f++)
        {
            float sum = b[f];

            // Loop over kernel positions
            for (int k = 0; k < kernel_size; k++)
            {
                // Loop over input channels
                for (int c = 0; c < input_channels; c++)
                {
                    // x[start + k][c]
                    int x_index =
                        (start + k)
                        * input_channels + c;

                    // W[k][c][f]
                    int w_index =
                        (k * input_channels + c)
                        * filters + f;

                    sum +=
                        x[x_index] * W[w_index];
                }
            }

            // y[t][f]
            y[t * filters + f] = sum;
        }
    }
}


void conv1d_backward(
    const float* x,
    const float* W,
    const float* dy,
    float* dx,
    float* dW,
    float* db,
    int input_length,
    int input_channels,
    int filters,
    int kernel_size,
    int stride
)
{
    // x:  (T, C)
    // W:  (K, C, F)
    // dy: (Q, F)
    // dx: (T, C)
    // dW: (K, C, F)
    // db: (F,)

    const int Q =
        (input_length - kernel_size)
        / stride + 1;


    // ========================================================
    // 1. Reset input gradient
    //
    // Parameter gradients must NOT be reset here.
    // ========================================================

    if (dx != nullptr)
    {
        std::memset(
            dx,
            0,
            input_length
            * input_channels
            * sizeof(float)
        );
    }


    // ========================================================
    // 2. Backward propagation
    // ========================================================

    for (int t = 0; t < Q; t++)
    {
        const int start = t * stride;

        for (int f = 0; f < filters; f++)
        {
            // Incoming scalar gradient
            const float g =
                dy[t * filters + f];


            // Accumulate bias gradient
            db[f] += g;


            for (int k = 0; k < kernel_size; k++)
            {
                for (int c = 0;
                     c < input_channels;
                     c++)
                {
                    int x_index =
                        (start + k)
                        * input_channels + c;

                    int w_index =
                        (k * input_channels + c)
                        * filters + f;


                    // ----------------------------------------
                    // Weight gradient accumulation
                    // ----------------------------------------

                    dW[w_index] +=
                        x[x_index] * g;


                    // ----------------------------------------
                    // Input gradient accumulation
                    //
                    // Overlapping convolution windows
                    // contribute to the same input element.
                    // ----------------------------------------

                    if (dx != nullptr)
                    {
                        dx[x_index] +=
                            W[w_index] * g;
                    }
                }
            }
        }
    }
}