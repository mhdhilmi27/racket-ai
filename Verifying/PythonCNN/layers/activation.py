import numpy as np
from .base import Layer


class ReLU(Layer):

    def __init__(self):
        super().__init__()

    def forward(self, x):

        self.mask = x > 0

        return np.maximum(x, 0)

    def backward(self, dout):

        return dout * self.mask

class Softmax(Layer):

    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x - np.max(x, axis=-1, keepdims=True)

        exp_x = np.exp(x)

        self.out = exp_x / np.sum(
            exp_x, axis=-1, keepdims=True
        )

        return self.out

    def backward(self, dout):
        p = self.out

        return p * (
                dout - np.sum(
            dout * p,
            axis=-1,
            keepdims=True
        )
        )


