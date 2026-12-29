class Trainer:
    def __init__(self, network, buffer, lr):
        self.network = network
        self.buffer = buffer
        self.lr = lr

    def train_step(self, batch_size):
        if len(self.buffer) < batch_size:
            return None

        batch = self.buffer.sample(batch_size)
        total_loss = 0.0
        for obs, z in batch:
            self.network.forward(obs)
            loss = self.network.backward(z, self.lr)
            print(f"z={z}, a={self.network.a.item()}, loss={loss}")
            total_loss += loss
        return total_loss / batch_size