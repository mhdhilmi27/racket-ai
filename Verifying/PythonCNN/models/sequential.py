import numpy as np


class Sequential:

    def __init__(self, layers):

        self.layers = layers

    def compile(self, optimizer, loss):

        self.optimizer = optimizer
        self.loss = loss

    def forward(self, x):

        for layer in self.layers:

            x = layer.forward(x)

        return x

    def backward(self, dout):

        for layer in reversed(self.layers):

            dout = layer.backward(dout)

        return dout

    def train_step(self, x, y):

        # Forward propagation
        y_pred = self.forward(x)

        # Classification loss
        ce_loss = self.loss.forward(y_pred, y)

        # Regularization loss
        reg_loss = self.regularization_loss()

        total_loss = ce_loss + reg_loss

        # Backpropagation
        dout = self.loss.backward()

        self.backward(dout)

        # Update parameters
        self.optimizer.step(self.layers)

        correct = np.sum(
            np.argmax(y_pred, axis=1) == y
        )

        return total_loss, ce_loss, reg_loss, correct

    def fit(
            self,
            X,
            y,
            epochs=100,
            batch_size=8,
            shuffle=True,
            validation_data=None
    ):

        history = {
            "total_loss": [],
            "ce_loss": [],
            "reg_loss": [],
            "accuracy": [],
            "val_total_loss": [],
            "val_ce_loss": [],
            "val_reg_loss": [],
            "val_accuracy": []
        }

        N = len(X)

        for epoch in range(epochs):

            indices = np.arange(N)

            if shuffle:
                np.random.shuffle(indices)

            epoch_total = 0.0
            epoch_ce = 0.0
            epoch_reg = 0.0
            epoch_correct = 0

            for start in range(0, N, batch_size):
                idx = indices[start:start + batch_size]

                xb = X[idx]
                yb = y[idx]

                total, ce, reg, correct = self.train_step(
                    xb, yb
                )

                # Weight by actual batch size
                # because the last batch may be smaller
                n = len(xb)

                epoch_total += total * n
                epoch_ce += ce * n
                epoch_reg += reg * n
                epoch_correct += correct

            epoch_total /= N
            epoch_ce /= N
            epoch_reg /= N
            epoch_acc = epoch_correct / N

            history["total_loss"].append(epoch_total)
            history["ce_loss"].append(epoch_ce)
            history["reg_loss"].append(epoch_reg)
            history["accuracy"].append(epoch_acc)

            message = (
                f"Epoch {epoch + 1:3d}/{epochs} | "
                f"Total: {epoch_total:.6f} | "
                f"CE: {epoch_ce:.6f} | "
                f"Reg: {epoch_reg:.6f} | "
                f"Acc: {epoch_acc:.4f}"
            )

            # Validation
            if validation_data is not None:
                X_val, y_val = validation_data

                val_pred = self.forward(X_val)

                val_ce = self.loss.forward(val_pred, y_val)
                val_reg = self.regularization_loss()

                val_total = val_ce + val_reg

                val_acc = np.mean(
                    np.argmax(val_pred, axis=1) == y_val
                )

                history["val_total_loss"].append(val_total)
                history["val_ce_loss"].append(val_ce)
                history["val_reg_loss"].append(val_reg)
                history["val_accuracy"].append(val_acc)

                message += (
                    f" | Val CE: {val_ce:.6f}"
                    f" | Val Acc: {val_acc:.4f}"
                )

            print(message)

        return history

    def predict(self, X):

        return self.forward(X)

    def evaluate(self, X, y):

        y_pred = self.forward(X)

        loss = self.loss.forward(y_pred, y)

        accuracy = np.mean(
            np.argmax(y_pred, axis=1) == y
        )

        return loss, accuracy

    def get_weights(self):

        weights = []

        for layer in self.layers:

            for param in layer.params.values():

                weights.append(param.copy())

        return weights

    def set_weights(self, weights):

        i = 0

        for layer in self.layers:

            for name in layer.params:

                layer.params[name][...] = weights[i]

                i += 1

    def regularization_loss(self):

        return sum(
            layer.regularization_loss()
            for layer in self.layers
        )