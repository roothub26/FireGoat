import chess
import numpy as np
from chess_engine.search.node import Node

class MCTS:
    def __init__(self, network, n_simulations, c=1.414):
        self.network = network
        self.n_simulations = n_simulations
        self.c = c

    def search(self, env):
        root = Node()
        root.untried_moves = env.legal_moves()
        for i in range(self.n_simulations):
            node, env_copy = self.selection(root, env)
            node, env_copy = self.expansion(node, env_copy)
            score = self.simulation(env_copy)
            self.backpropagation(node, score)
        if not root.children:
            return None
        best_move = max(root.children, key=lambda m:root.children[m].N)
        return best_move

    def selection(self, node, env):
        env_copy = env.clone()

        while not node.untried_moves and node.children:
            side = 1 if env_copy.board.turn == chess.WHITE else -1
            move, child = self.select_child(node, side)
            env_copy.move(move)
            node = child

        return node, env_copy

    def select_child(self, node, side):
        max_score = None
        best_move = None
        child_max = None
        for move, child in node.children.items():
            score = side * child.Q + self.c * np.sqrt(node.N / (1 + child.N))
            if max_score is None or score > max_score:
                max_score = score
                best_move = move
                child_max = child
        return best_move, child_max

    def expansion(self, node, env):
        if not node.untried_moves:
            return node, env
        move = node.untried_moves.pop()
        env.move(move)
        child = Node(parent=node)
        child.untried_moves = env.legal_moves()
        node.children[move] = child
        return child, env

    def simulation(self, env):
        if env.is_game_over():
            result = env.result()
            if result == "1-0":
                return 1.0
            elif result == "0-1":
                return -1.0
            else:
                return 0.0
        obs = env.get_observation()
        score = self.network.forward(obs)
        return score

    def backpropagation(self, node, score):
        while node:
            node.N += 1
            node.W += score
            node.Q = node.W / node.N
            node = node.parent