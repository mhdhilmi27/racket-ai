import numpy as np


class Adam:

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):

        self.learning_rate = learning_rate

        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.m = {}
        self.v = {}

        self.t = 0

    def step(self, layers):

        self.t += 1

        for i, layer in enumerate(layers):

            for name in layer.params:

                key = (i, name)

                param = layer.params[name]
                grad = layer.grads[name]

                if key not in self.m:

                    self.m[key] = np.zeros_like(param)
                    self.v[key] = np.zeros_like(param)

                self.m[key] = (
                    self.beta1 * self.m[key]
                    + (1 - self.beta1) * grad
                )

                self.v[key] = (
                    self.beta2 * self.v[key]
                    + (1 - self.beta2) * grad**2
                )

                m_hat = self.m[key] / (
                    1 - self.beta1**self.t
                )

                v_hat = self.v[key] / (
                    1 - self.beta2**self.t
                )

                param -= (
                    self.learning_rate
                    * m_hat
                    / (np.sqrt(v_hat) + self.epsilon)
                )