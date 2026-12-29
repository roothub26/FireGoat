import os
from chess_engine.chess_env import ChessEnv
from chess_engine.network import Network
from chess_engine.search.mcts import MCTS
from chess_engine.training.replay_buffer import ReplayBuffer
from chess_engine.training.self_play import SelfPlay
from chess_engine.training.trainer import Trainer

INPUT_SIZE = 67
HIDDEN_SIZE = 67

N_SIMULATIONS = 1200
C = 1.414

LR = 0.0001
BATCH_SIZE = 64
CAPACITY = 100000
N_ITERATIONS = 30
N_GAMES_PER_ITERATION = 20
N_TRAIN_STEPS = 200

def train():
    os.makedirs("../checkpoints", exist_ok=True)

    env = ChessEnv()
    network = Network(HIDDEN_SIZE)
    mcts = MCTS(network, N_SIMULATIONS, C)
    buffer = ReplayBuffer(CAPACITY)
    trainer = Trainer(network, buffer, LR)
    self_play = SelfPlay(env, mcts)

    for i in range(N_ITERATIONS):
        for j in range(N_GAMES_PER_ITERATION):
            scores = self_play.play_game()
            for obs, z in scores:
                buffer.add(obs, z)

        loss = None
        for k in range(N_TRAIN_STEPS):
            loss = trainer.train_step(BATCH_SIZE)

        if loss is not None:
            print(f"iteration: {i}, buffer: {len(buffer)}, loss: {loss}")
        else:
            print(f"iteration: {i}, buffer: {len(buffer)}, loss: None")

        network.save(f"../checkpoints/network_{i}.npz")

    network.save("../checkpoints/network_final.npz")

if __name__ == "__main__":
    train()