import numpy as np

class Network:
    def __init__(self, hidden_size):
        self.w1 = np.random.randn(hidden_size, 67) * np.sqrt(2.0 / 67.0)
        self.b1 = np.zeros(hidden_size)
        self.w2 = np.random.randn(hidden_size, hidden_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros(hidden_size)
        self.w3 = np.random.randn(1, hidden_size) * np.sqrt(2.0 / (hidden_size + 1))
        self.b3 = np.zeros(1)

        self.x = None
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.a2 = None
        self.z3 = None
        self.a = None

    def forward(self, x):
        self.x = x
        self.z1 = np.matmul(self.w1, x) + self.b1
        self.a1 = np.maximum(0, self.z1)
        self.z2 = np.matmul(self.w2, self.a1) + self.b2
        self.a2 = np.maximum(0, self.z2)
        self.z3 = np.matmul(self.w3, self.a2) + self.b3
        self.a = np.tanh(self.z3)
        return self.a.item()

    def backward(self, y_target, lr):
        dl_da = 2.0 * (self.a - y_target)
        dl_dz3 = dl_da * (1.0 - self.a ** 2)
        dl_dw3 = np.outer(dl_dz3, self.a2)
        dl_db3 = dl_dz3
        dl_da2 = np.matmul(self.w3.T, dl_dz3)
        dl_dz2 = dl_da2 * (self.z2 > 0)
        dl_dw2 = np.outer(dl_dz2, self.a1)
        dl_db2 = dl_dz2
        dl_da1 = np.matmul(self.w2.T, dl_dz2)
        dl_dz1 = dl_da1 * (self.z1 > 0)
        dl_dw1 = np.outer(dl_dz1, self.x)
        dl_db1 = dl_dz1

        self.w3 -= lr * dl_dw3
        self.b3 -= lr * dl_db3
        self.w2 -= lr * dl_dw2
        self.b2 -= lr * dl_db2
        self.w1 -= lr * dl_dw1
        self.b1 -= lr * dl_db1

        return ((y_target - self.a) ** 2).item()

    def save(self, path):
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2, w3=self.w3, b3=self.b3)

    def load(self, path):
        with np.load(path) as data:
            self.w1 = data['w1']
            self.b1 = data['b1']
            self.w2 = data['w2']
            self.b2 = data['b2']
            self.w3 = data['w3']
            self.b3 = data['b3']