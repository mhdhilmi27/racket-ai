class Layer:

    def __init__(self, l2_reg=0.0):

        self.params = {}
        self.grads = {}

        self.l2_reg = l2_reg

    def forward(self, x):

        raise NotImplementedError

    def backward(self, dout):

        raise NotImplementedError

    def regularization_loss(self):

        if "W" not in self.params:
            return 0.0

        W = self.params["W"]

        return self.l2_reg * (W ** 2).sum()