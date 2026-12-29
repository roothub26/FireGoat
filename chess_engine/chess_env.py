import numpy as np
import chess

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6
}

class ChessEnv:
    def __init__(self):
        self.board = chess.Board()

    def move(self, move):
        mover = self.board.turn
        self.board.push(move)
        done = self.board.is_game_over()
        reward = 0
        if done:
            result = self.board.result()
            if result == "1-0":
                reward = 1 if mover == chess.WHITE else -1
            elif result == "0-1":
                reward = 1 if mover == chess.BLACK else -1
        return reward, done

    def legal_moves(self):
        return list(self.board.legal_moves)

    def is_game_over(self):
        return self.board.is_game_over()

    def result(self):
        return self.board.result()

    def reset(self):
        self.board = chess.Board()

    def clone(self):
        clone = ChessEnv()
        clone.board = self.board.copy()
        return clone

    def get_observation(self):
        obs = np.zeros(67, np.float32)

        for square, piece in self.board.piece_map().items():
            value = PIECE_VALUES[piece.piece_type]
            if piece.color == chess.BLACK:
                value = -value
            obs[square] = value

        scw = 1.0 if self.board.has_kingside_castling_rights(chess.WHITE) else 0.0
        lcw = 2.0 if self.board.has_queenside_castling_rights(chess.WHITE) else 0.0
        scb = 4.0 if self.board.has_kingside_castling_rights(chess.BLACK) else 0.0
        lcb = 8.0 if self.board.has_queenside_castling_rights(chess.BLACK) else 0.0

        obs[64] = 1.0 if self.board.turn == chess.WHITE else -1.0
        obs[65] = scw + lcw + scb + lcb
        obs[66] = self.board.ep_square if self.board.ep_square is not None else -1.0

        return obs