import numpy as np


def random_move(available_moves: list[tuple[int, int]]) -> tuple[int, int]:
    return available_moves[np.random.randint(len(available_moves))]
