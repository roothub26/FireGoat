import sys
from chess_engine.chess_env import ChessEnv
from chess_engine.main import HIDDEN_SIZE
from chess_engine.network import Network
from chess_engine.search.mcts import MCTS

network = Network(HIDDEN_SIZE)
network.load("checkpoints/network_final.npz")
mcts = MCTS(network, 600)
env = ChessEnv()

def send(msg):
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()

def handle_position(tokens):
    global env
    env = ChessEnv()
    if "startpos" in tokens:
        env.board.reset()
        idx = tokens.index("startpos") + 1
    elif "fen" in tokens:
        fen_idx = tokens.index("fen")
        idx = tokens.index("moves") if "moves" in tokens else len(tokens)
        fen = " ".join(tokens[fen_idx+1:idx])
        env.board.set_fen(fen)
    else:
        return
    if idx < len(tokens) and tokens[idx] == "moves":
        for uci_move in tokens[idx+1:]:
            env.board.push_uci(uci_move)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue

    tokens = line.split()
    cmd = tokens[0]

    if cmd == "uci":
        send("id name FireGoat")
        send("id author Ruslan Kuznetsov")
        send("uciok")
    elif cmd == "isready":
        send("readyok")
    elif cmd == "ucinewgame":
        env.board.reset()
    elif cmd == "position":
        handle_position(tokens)
    elif cmd == "go":
        move = mcts.search(env)
        if move is None:
            send("bestmove 0000")
        else:
            send(f"bestmove {move.uci()}")
    elif cmd == "quit":
        break