import random

class SelfPlay:
    def __init__(self, env, mcts):
        self.history = []
        self.scores = []
        self.env = env
        self.mcts = mcts

    def play_game(self):
        self.clear()

        for i in  range(random.randint(10, 20)):
            moves = self.env.legal_moves()
            if not moves:
                break
            self.env.board.push(random.choice(moves))

        while not self.env.is_game_over():
            obs = self.env.get_observation()
            move = self.mcts.search(self.env)
            if move is None:
                break
            self.history.append(obs)
            self.env.move(move)

        result = self.env.result()

        if result == "1-0":
            z = 1.0
        elif result == "0-1":
            z = -1.0
        else:
            z = 0.0

        for obs in self.history:
            self.scores.append((obs, z))

        return self.scores

    def clear(self):
        self.history = []
        self.scores = []
        self.env.reset()