# Word spelling (MuJoCo, Franka)

A Franka spells words with lettered, coloured blocks. One overhead image goes to a VLM at the
start; after that the robot keeps its own memory of every cell. For each console command
(a 3 to 6 letter word plus an optional constraint in plain English), a language model writes the
PDDL goal and constraints, a symbolic planner solves them, and the arm does the pick-and-place.

```
  top0  top1  top2  top3  top4  top5      storage row
  w0    w1    w2    w3    w4    w5        word row (read left to right)
  bot0  bot1  bot2  bot3  bot4  bot5      storage row
                 [robot]
```

![after "CAT" then "STAR adjacent letters differ in colour"](docs/star_after.png)

## Run

From this folder, with the repo's venv (`pip install -r ../requirements.txt`):

```bash
python spell.py --offline                     # no API key: sim ground truth + offline rule parser
export GEMINI_API_KEY=...                     # then the real pipeline:
python spell.py                               # Gemini reads the image and writes the PDDL
python spell.py --viewer                      # watch the arm (mjpython on a Mac)
python spell.py --offline --gif run.gif --commands "CAT" "STAR adjacent letters differ in colour"
python test_word.py                           # offline planner / parser checks
```

Console:

```
> CAT
> CAT vowels red, consonants blue
> STAR adjacent letters differ in colour
> RATE never put R in the centre
> TAR place A before T
> DOG centered
> state            (print the robot's memory)
> quit
```

Each run writes `runs/<time>/`: the image the VLM saw, `memory.json`, and for every command
`domain.pddl`, `problem.pddl`, `plan.txt`, `spec.json` and `after.png`.

## Real robot

1. **Calibrate** (once per table setup). Put a block on each row's two end cells in turn, hand-guide
   the gripper onto it at grasp height and press Enter:
   ```bash
   python calibrate.py            # 6 points: top0/top5, w0/w5, bot0/bot5 -> calibration.json
   python calibrate.py --all      # or all 18 cells
   python calibrate.py --check    # print the positions and compare spacing with word_config.toml
   ```
   `calibration.json` is `{"top0": [x, y, z], ...}` in metres in the robot base frame, z being the
   tool point at grasp height, plus an optional `"gripper_open_width": 0.06`: `real.py` opens the
   gripper with `goto_gripper(width)` instead of `open_gripper()` so the fingers don't open into the
   next row (default `[franka] gripper_open_width` in `word_config.toml`; `--check` warns if it
   could hit a neighbouring block). Cells between the measured ones are interpolated, so slightly
   rotated or uneven rows are fine. `scene.cell_xy()` / `cell_grasp_z()` use it whenever the file
   exists (the sim too), and fall back to `[layout]` otherwise. `--from-config` writes the ideal
   layout as a starting file to edit by hand.
2. **Run** with `real.py`: same pipeline as `spell.py`, moves sent through frankapy the same way as
   `sim/franka_real.py` (it reuses its `MotionPlanner` and `run_steps`). It refuses to move the
   real arm without a calibration.
   ```bash
   python real.py --assume-initial --goal-model rules --dry-run --commands "CAT"     # no robot
   python real.py --assume-initial --sim-check                                        # same commands, MuJoCo arm
   python real.py --assume-initial --z-offset 0.05 --no-gripper --step                # no blocks, 5 cm high
   python real.py --image table.jpg --step                                            # Gemini reads a real photo
   python real.py --memory runs/real-.../memory.json                                  # resume where you stopped
   ```
   Add `--smooth` to stream each straight line (lift, traverse, descend) as one continuous
   minimum-jerk motion through frankapy's dynamic joint skill, instead of a chain of
   `goto_joints` calls that each start and stop.
   Starting state is one of `--image` (photo -> Gemini), `--memory` (an earlier run's memory) or
   `--assume-initial` (`[initial]` in the config). Keep a hand on the e-stop: it is open loop.

## How it works

| Step | File | What happens |
|---|---|---|
| Scene | `scene.py`, `word_config.toml` | Builds the MJCF: Panda from `sim/`, cell pads, cubes with letter textures (PIL). The starting arrangement is `[initial]` in the config. |
| Perception (once) | `perception.py` | Overhead render (robot hidden) -> Gemini Robotics-ER returns `{row, col, letter, color}` for every block. Reuses `GeminiVLM` and the vote-until-two-agree loop from `gemini-robotics-er2/vlm.py`. `--perception oracle` reads the sim instead. |
| Memory | `domain.py` | `WorldMemory`: cell -> block. Updated after every move; the robot never looks again. Init facts for PDDL are always generated from memory, never by the model, so it can't invent blocks. |
| Goal model | `goal_gen.py` | The model gets the domain, the init facts, the word and the constraint, and returns `goal`, `constraints` (PDDL3), `extra_precondition` and a one-line reading. The PDDL is parsed and checked (does the goal really spell the word with the blocks on the table?); on an error the model is asked again with the error. `--goal-model rules` is an offline parser for the phrasings above. |
| Planner | `logic.py`, `planner.py` | A* (unit cost, as in Lab 3's SymPlanner) over (cell contents x constraint automaton). |
| Execution | `spell.py` | `GridSim.pick_and_place` from `sim/grid_sim.py` (mink IK + Lab 3 PD control). After each command the memory is compared with the sim's ground truth, only as a check for us. |

### Domain

One action, `(move ?b ?from ?to)`: precondition `(at ?b ?from) (empty ?to)` plus any extra
precondition from the model. Static facts: `letter`, `color`, `vowel`, `word-cell`,
`storage-cell`, `top-cell`, `bottom-cell`, `left-of`, `adjacent`. Goals refer to blocks by letter
and colour with `exists`, so the planner picks which physical block to use (there are two A's
and two T's).

### Constraints

The user's constraint can end up in three places, and the goal model picks:

- **Goal** (final state only): "vowels red, consonants blue", "adjacent letters differ in colour".
- **Trajectory constraints** (PDDL3): `always`, `sometime`, `at-most-once`, `sometime-before`,
  `sometime-after`, `at end`, plus LTLf `next` / `until`. Example: "never put R in the centre" is
  `(always (not (exists (?b - block ?c - cell) (and (at ?b ?c) (letter ?b r) (or (= ?c w2) (= ?c w3))))))`.
  These are compiled to an automaton on the fly by formula progression: the automaton state is
  the formula still left to satisfy, stored in the search node next to the cell contents. A
  branch dies as soon as its formula progresses to false; a node is a goal when the goal holds
  and the remaining formula accepts at the end of the trace. Constraints are checked on every
  state the robot creates (so "never put R in the centre" still works if R starts there: the
  robot just takes it out).
- **Extra move precondition**: e.g. "don't slide blocks along the word row" is
  `(not (and (word-cell ?from) (word-cell ?to)))`.

### Heuristic

Before searching, a small backtracking search finds up to 50 cheapest arrangements of the word
row that can satisfy the goal (it evaluates the goal in 3-valued logic on partial assignments,
so wrong letters are pruned early). `h(s)` is the minimum over these arrangements of the blocks
still out of place. Goal checks use the real formula, so any satisfying arrangement is accepted.

## Defaults and limits

- The word starts at `w0` and the rest of the word row must be empty, unless the constraint
  says otherwise ("centered", "start at position 2").
- Perception happens once. If the VLM misreads a block, the robot trusts its reading (a warning is
  printed when it differs from the sim).
- If a pick-and-place fails, execution stops and the memory may no longer match the table.
- The offline rule parser only knows the phrasings listed above; anything else needs the LLM.
