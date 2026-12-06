import numpy as np
from .base import Layer


class Conv1D(Layer):

    def __init__(
        self,
        input_channels,
        filters,
        kernel_size,
        strides=1,
        l2_reg=0.0
    ):

        super().__init__(l2_reg=l2_reg)

        self.kernel_size = kernel_size
        self.strides = strides
        self.filters = filters

        fan_in = kernel_size * input_channels

        # W: (K, C, F)
        self.params["W"] = (
            np.random.randn(
                kernel_size,
                input_channels,
                filters
            ) * np.sqrt(2.0 / fan_in)
        ).astype(np.float32)

        # b: (F,)
        self.params["b"] = np.zeros(
            filters,
            dtype=np.float32
        )

    def forward(self, x):

        # x: (B, T, C)
        self.x = x

        B, T, C = x.shape

        K = self.kernel_size
        S = self.strides
        F = self.filters

        Q = (T - K) // S + 1

        # W_flat: (K*C, F)
        W_flat = self.params["W"].reshape(K * C, F)

        b = self.params["b"]

        # Output: (B, Q, F)
        out = np.zeros(
            (B, Q, F),
            dtype=x.dtype
        )

        for t in range(Q):

            start = t * S

            # Extract window: (B, K, C)
            window = x[:, start:start + K, :]

            # Flatten window: (B, K*C)
            window = window.reshape(B, K * C)

            # Matrix multiplication: (B, F)
            out[:, t, :] = window @ W_flat + b

        return out

    def backward(self, dout):

        x = self.x

        B, T, C = x.shape

        K = self.kernel_size
        S = self.strides
        F = self.filters

        Q = dout.shape[1]

        W = self.params["W"]
        W_flat = W.reshape(K * C, F)

        # Input gradient: (B, T, C)
        dx = np.zeros_like(x)

        # Flattened weight gradient: (K*C, F)
        dW_flat = np.zeros_like(W_flat)

        # Bias gradient: (F,)
        db = np.sum(dout, axis=(0, 1))

        for t in range(Q):

            start = t * S

            # Input window: (B, K*C)
            window = x[:, start:start + K, :]
            window = window.reshape(B, K * C)

            # Incoming gradient: (B, F)
            dy = dout[:, t, :]

            # Accumulate shared kernel gradients
            # (K*C, B) @ (B, F)
            dW_flat += window.T @ dy

            # Calculate input window gradient
            # (B, F) @ (F, K*C)
            dx_window = dy @ W_flat.T

            # Accumulate overlapping window gradients
            dx[:, start:start + K, :] += (
                dx_window.reshape(B, K, C)
            )

        # Add L2 gradient AFTER accumulating all windows
        self.grads["W"] = (
            dW_flat.reshape(W.shape)
            + 2 * self.l2_reg * W
        )

        self.grads["b"] = db

        return dx