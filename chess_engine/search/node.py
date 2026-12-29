class Node:
    def __init__(self, parent=None):
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.children = {}
        self.untried_moves = []
        self.parent = parent