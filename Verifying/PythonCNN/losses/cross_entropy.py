import numpy as np


class CategoricalCrossentropy:

    def forward(self, y_pred, y_true):

        self.y_pred = y_pred
        self.y_true = y_true

        B = y_pred.shape[0]

        p = y_pred[np.arange(B), y_true]

        return -np.mean(np.log(p + 1e-12))

    def backward(self):

        B = self.y_pred.shape[0]

        grad = np.zeros_like(self.y_pred)

        grad[np.arange(B), self.y_true] = (
            -1.0 / (
                self.y_pred[np.arange(B), self.y_true]
                + 1e-12
            )
        )

        return grad / B