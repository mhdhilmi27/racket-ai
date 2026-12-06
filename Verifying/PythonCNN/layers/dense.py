import numpy as np
from .base import Layer


class Dense(Layer):

    def __init__(
        self,
        input_dim,
        output_dim,
        l2_reg=0.0
    ):

        super().__init__(l2_reg=l2_reg)

        # W: (D, M)
        self.params["W"] = (
            np.random.randn(input_dim, output_dim)
            * np.sqrt(2.0 / input_dim)
        ).astype(np.float32)

        # b: (M,)
        self.params["b"] = np.zeros(
            output_dim,
            dtype=np.float32
        )

    def forward(self, x):

        # x: (B, D)
        self.x = x

        W = self.params["W"]
        b = self.params["b"]

        # y: (B, M)
        return x @ W + b

    def backward(self, dout):

        # dout: (B, M)
        W = self.params["W"]

        # Weight gradient: (D, M)
        self.grads["W"] = (
            self.x.T @ dout
            + 2 * self.l2_reg * W
        )

        # Bias gradient: (M,)
        self.grads["b"] = np.sum(dout, axis=0)

        # Input gradient: (B, D)
        dx = dout @ W.T

        return dx