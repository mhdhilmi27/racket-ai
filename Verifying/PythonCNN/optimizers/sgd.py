class SGD:

    def __init__(self, learning_rate=0.01):

        self.learning_rate = learning_rate

    def step(self, layers):

        for layer in layers:

            for name in layer.params:

                layer.params[name] -= (
                    self.learning_rate
                    * layer.grads[name]
                )