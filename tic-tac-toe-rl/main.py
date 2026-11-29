import json

import numpy as np

from environment import Environment, TicTacToeBoard, MoveError
from learners import QLearner


BOARD_SIZE = 3

WIN_REWARD = 500
LOSE_REWARD = -500
TIE_REWARD = 50
MIDGAME_REWARD = -1
ENV_RHO = 0.
HUMAN_FIRST = True

Q_ALPHA = 0.1
Q_GAMMA = 0.99
Q_EPSILON = 0.1

EPISODES = 1000
MAX_STEPS_PER_EPISODE = 100


def main():
    # initialize
    np.random.seed(0)
    board = TicTacToeBoard(BOARD_SIZE)
    environment = Environment(
        board,
        opponent_first=HUMAN_FIRST,
        win_reward=WIN_REWARD,
        lose_reward=LOSE_REWARD,
        tie_reward=TIE_REWARD,
        midgame_reward=MIDGAME_REWARD,
        rho=ENV_RHO
    )
    learner = QLearner(
        board,
        alpha=Q_ALPHA,
        gamma=Q_GAMMA,
        epsilon=Q_EPSILON,
        json_file="tictactoe_state_actions.json"
    )

    # train
    print("Starting training...")
    for _ in range(EPISODES):
        environment.reset()
        for step in range(MAX_STEPS_PER_EPISODE):
            state = environment.board.state
            action = learner.determine_action(explore=True)
            next_state, reward, is_done = environment.step(action)
            learner.update(state, action, reward, next_state)
            if is_done:
                break

    # testing: play game
    while True:
        board.reset()
        current_player = "X"
        while board.check_winner() is None:
            if (current_player == "O") ^ HUMAN_FIRST:
                # human's turn
                print(board.state.replace("/", "\n"))
                move = None
                while move is None:
                    move_str = input("Enter your move. ").strip()
                    try:
                        move = tuple(int(i) for i in move_str.replace(" ", "").split(","))
                        if len(move) != 2:
                            print(f"Could not understand move {move_str}. Enter two comma separated integers between 0 and {board.size - 1}.")
                            move = None
                    except MoveError as e:
                        print(e)
                        move = None
                    except ValueError:
                        print(f"Could not understand move {move_str}. Enter two comma separated integers between 0 and {board.size - 1}.")
                        move = None
                board.play(current_player, move)
            else:
                # robot's turn
                board.play(current_player, learner.determine_action())
            current_player = "O" if current_player == "X" else "X"

        # print winner
        winner = board.check_winner()
        if winner == "-":
            print("Tie game!")
        elif (winner == "O") ^ HUMAN_FIRST:
            print("Congrats! You won!")
        else:
            print("Robot won. Better luck next time!")

        again: bool | None = None
        while again is None:
            again_str = input("Play again? ").strip()
            if again_str.lower() in ("y", "yes"):
                again = True
            elif again_str.lower() in ("n", "no"):
                again = False
            else:
                print(f"Unknown input {again_str}. Enter \"yes\" or \"no\".")
        if not again:
            break


def load_json():
    all_vals = list(TicTacToeBoard.all_possible_boards_and_moves(3))
    with open("tictactoe_state_actions.json", "w") as file:
        json.dump(all_vals, file)


if __name__ == '__main__':
    # load_json()
    main()
