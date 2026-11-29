import itertools
from collections import deque
from typing import Callable, Generator

import numpy as np

import utils


class MoveError(ValueError):
    pass


class TicTacToeBoard:
    def __init__(self, size: int = 3):
        self._size = size
        self._state = ""
        self._current_turn = ""
        self._moves_left = size ** 2
        self._cached_winner: str | None = None
        self._accurate_cache = False
        self.reset()

    @property
    def size(self) -> int:
        return self._size

    @property
    def state(self) -> str:
        return self._state

    @staticmethod
    def all_possible_boards_and_moves(board_size: int) -> Generator[tuple[str, list[tuple[int, int]]], None, None]:
        board = TicTacToeBoard(board_size)
        queue = deque()
        queue.append(board.state)
        seen = set[str]()
        while len(queue) > 0:
            state = queue.popleft()
            seen.add(state)
            board._set_state(state)
            yield state, board.available_moves()
            for move in board.available_moves():
                board.play(board._current_turn, move)
                new_state = board.state
                if new_state not in seen:
                    queue.append(new_state)
                board._set_state(state)

    def _set_state(self, state: str):
        numx = sum(1 for c in state if c == "X")
        numo = sum(1 for c in state if c == "O")
        if numx == numo:
            self._current_turn = "X"
        elif numx == numo + 1:
            self._current_turn = "O"
        else:
            raise ValueError(f"Unacceptable state: {state}")
        self._state = state
        self._moves_left = sum(1 for c in state if c == "-")
        self._cached_winner = None
        self._accurate_cache = False

    def _square_to_idx(self, square: tuple[int, int]) -> int:
        row, col = square
        if row < 0:
            row += self.size
        if col < 0:
            col += self.size
        return row * (self.size + 1) + col

    def val_at(self, square: tuple[int, int]) -> str:
        return self.state[self._square_to_idx(square)]

    def reset(self):
        self._set_state("/".join(["-" * self.size] * self.size))

    def _check_single_line(self, idx_to_square: Callable[[int], tuple[int, int]]) -> str | None:
        val = self.val_at(idx_to_square(0))
        if val != "-" and all(self.val_at(idx_to_square(i)) == val for i in range(1, self.size)):
            return val
        return None

    def check_winner(self) -> str | None:
        if self._accurate_cache:
            return self._cached_winner
        winner = None
        for rc in range(self.size):
            # row
            if (winner := self._check_single_line(lambda i: (rc, i))) is not None:
                break
            # col
            if (winner := self._check_single_line(lambda i: (i, rc))) is not None:
                break
        # pos diag
        if winner is None:
            winner = self._check_single_line(lambda i: (i, i))
        # neg diag
        if winner is None:
            winner = self._check_single_line(lambda i: (-1 - i, i))

        if winner is None and self._moves_left == 0:
            winner = "-"
        self._cached_winner = winner
        self._accurate_cache = True
        return winner

    def is_done(self) -> bool:
        return self.check_winner() is not None

    def play(self, player: str, move: tuple[int, int]) -> str | None:
        if (winner := self.check_winner()) is not None:
            if winner == "-":
                raise MoveError("Cannot play further - tie game!")
            raise MoveError(f"Cannot play further - {winner} already won!")
        if self._current_turn != player:
            raise MoveError(f"It is {self._current_turn}'s turn, not {player}'s")
        if move[0] >= self.size or move[0] < -self.size or move[1] >= self.size or move[1] < -self.size:
            raise MoveError(f"Move {move} is out of bounds - values must be between 0 and {self.size - 1}.")
        idx = self._square_to_idx(move)
        if self.state[idx] != "-":
            raise MoveError("Square is not empty")
        self._set_state(self.state[:idx] + player + self.state[idx + 1:])
        return self.check_winner()

    def available_moves(self) -> list[tuple[int, int]]:
        if self.check_winner() is not None:
            return []
        moves = []
        for row, col in itertools.product(range(self.size), repeat=2):
            if self.val_at((row, col)) == "-":
                moves.append((row, col))
        return moves


class Environment:
    def __init__(self, board: TicTacToeBoard, win_reward: int = 500, lose_reward: int = -500, tie_reward: int = -50, midgame_reward: int = -1, rho: float = 0., opponent_first: bool = True):
        self._board = board
        self._win_reward = win_reward
        self._lose_reward = lose_reward
        self._tie_reward = tie_reward
        self._midgame_reward = midgame_reward
        self._rho = rho
        self._opponent_first = opponent_first
        self._robot_player = "O" if self._opponent_first else "X"
        self._opponent_player = "X" if self._opponent_first else "O"
        self.reset()

    @property
    def board(self) -> TicTacToeBoard:
        return self._board

    @property
    def opponent_first(self) -> bool:
        return self._opponent_first

    @property
    def robot_player(self) -> str:
        return self._robot_player

    @property
    def opponent_player(self) -> str:
        return self._opponent_player

    def reset(self):
        self._board.reset()
        if self._opponent_first:
            self.opponent_move()

    def opponent_move(self):
        self._board.play(self._opponent_player, utils.random_move(self._board.available_moves()))

    def get_current_reward(self):
        winner = self._board.check_winner()
        if winner is not None:
            return self._win_reward if winner == self._robot_player else self._lose_reward
        moves_remaining = len(self._board.available_moves())
        return self._midgame_reward if moves_remaining > 0 else self._tie_reward

    def step(self, action: tuple[int, int]):
        if np.random.rand() < self._rho:
            action = utils.random_move(self._board.available_moves())
        self._board.play(self._robot_player, action)
        if self._board.check_winner() == self._robot_player:
            return self._board.state, self.get_current_reward(), True
        self.opponent_move()
        return self._board.state, self.get_current_reward(), self._board.is_done()
