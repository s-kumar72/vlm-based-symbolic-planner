import json

import numpy as np

from environment import TicTacToeBoard
import utils


class QLearner:
    def __init__(self, board: TicTacToeBoard, alpha: float = 0.1, gamma: float = 0.99, epsilon: float = 0.9, json_file: str | None = None):
        self._board = board
        self._alpha = alpha
        self._gamma = gamma
        self._epsilon = epsilon
        self._q_vals = {}
        if json_file is None:
            state_actions = TicTacToeBoard.all_possible_boards_and_moves(self._board.size)
        else:
            with open(json_file, "r") as file:
                state_actions = json.load(file)
        for state, actions in state_actions:
            self._q_vals[state] = {"null": np.random.rand()}
            for action in actions:
                self._q_vals[state][tuple(action)] = np.random.rand()

    def determine_action(self, state: str | None = None, explore: bool = False) -> tuple[int, int]:
        if state is None:
            state = self._board.state
        moves = self._board.available_moves()
        if explore and np.random.rand() < self._epsilon:
            return utils.random_move(moves)
        return max(moves, key=self._q_vals[state].get)

    def update(self, state: str, action: tuple[int, int], reward: float, next_state: str):
        # Sutton and Barlow Q-Learning update rule
        best_next = max(self._q_vals[next_state].values())
        self._q_vals[state][action] += self._alpha * (reward + self._gamma * best_next - self._q_vals[state][action])
