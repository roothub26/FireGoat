import random

class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = []
        self.capacity = capacity

    def add(self, obs, z):
        if len(self.buffer) == self.capacity:
            self.buffer.pop(0)
        self.buffer.append((obs, z))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)