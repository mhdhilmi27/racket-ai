#include "activation.h"


void relu_forward(
    float* x,
    int size
)
{
    // Overwrite negative values with zero

    for (int i = 0; i < size; i++)
    {
        if (x[i] < 0.0f)
        {
            x[i] = 0.0f;
        }
    }
}


void relu_backward(
    const float* activated,
    float* gradient,
    int size
)
{
    // activated: Output from ReLU forward
    // gradient: Incoming gradient
    //
    // The incoming gradient is modified in place.

    for (int i = 0; i < size; i++)
    {
        if (activated[i] <= 0.0f)
        {
            gradient[i] = 0.0f;
        }
    }
}