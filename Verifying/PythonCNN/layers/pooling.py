import numpy as np
from .base import Layer


class MaxPooling1D(Layer):

    def __init__(self, pool_size=2, strides=None):
        super().__init__()

        self.pool_size = pool_size

        self.strides = (
            pool_size if strides is None else strides
        )

    def forward(self, x):

        self.input_shape = x.shape

        B, T, C = x.shape

        P = self.pool_size
        S = self.strides

        T_out = (T - P) // S + 1

        out = np.zeros((B, T_out, C))

        self.indices = np.zeros(
            (B, T_out, C), dtype=int
        )

        for t in range(T_out):

            start = t * S

            window = x[:, start:start + P, :]

            out[:, t, :] = np.max(window, axis=1)

            self.indices[:, t, :] = (
                start + np.argmax(window, axis=1)
            )

        return out

    def backward(self, dout):

        B, T, C = self.input_shape

        dx = np.zeros(self.input_shape)

        for b in range(B):
            for t in range(dout.shape[1]):
                for c in range(C):

                    index = self.indices[b, t, c]

                    dx[b, index, c] += dout[b, t, c]

        return dx


class AveragePooling1D(Layer):

    def __init__(self, pool_size=2, strides=None):
        super().__init__()

        self.pool_size = pool_size

        self.strides = (
            pool_size if strides is None else strides
        )

    def forward(self, x):

        self.input_shape = x.shape

        B, T, C = x.shape

        P = self.pool_size
        S = self.strides

        T_out = (T - P) // S + 1

        out = np.zeros((B, T_out, C))

        for t in range(T_out):

            start = t * S

            out[:, t, :] = np.mean(
                x[:, start:start + P, :],
                axis=1
            )

        return out

    def backward(self, dout):

        dx = np.zeros(self.input_shape)

        P = self.pool_size
        S = self.strides

        for t in range(dout.shape[1]):

            start = t * S

            dx[:, start:start + P, :] += (
                dout[:, t:t + 1, :] / P
            )

        return dx
class GlobalMaxPooling1D(Layer):

    def __init__(self):
        super().__init__()

    def forward(self, x):

        self.input_shape = x.shape

        self.indices = np.argmax(x, axis=1)

        return np.max(x, axis=1)

    def backward(self, dout):

        B, T, C = self.input_shape

        dx = np.zeros(self.input_shape)

        for b in range(B):
            for c in range(C):

                index = self.indices[b, c]

                dx[b, index, c] = dout[b, c]

        return dx

class GlobalAveragePooling1D(Layer):

    def __init__(self):
        super().__init__()

    def forward(self, x):

        self.input_shape = x.shape

        return np.mean(x, axis=1)

    def backward(self, dout):

        B, T, C = self.input_shape

        return np.broadcast_to(
            dout[:, None, :] / T,
            self.input_shape
        ).copy()