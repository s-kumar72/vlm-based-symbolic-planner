"""Franka spells words with lettered blocks in MuJoCo.

  1. One overhead image of the table goes to the VLM, which reports each block's cell, letter, colour.
  2. From then on the robot keeps its own memory of what is in every cell.
  3. For every console command ("WORD [constraint]") the goal model writes the PDDL goal /
     PDDL3 constraints / extra move precondition, the symbolic planner solves it, and the arm
     executes the pick-and-place moves. Memory is updated after each move.

    python spell.py                                  # Gemini perception + Gemini goal model
    python spell.py --offline                        # no API key: sim ground truth + rule parser
    python spell.py --offline --commands "CAT" "RATE vowels red, consonants blue"
    python spell.py --viewer                         # watch it (on a Mac use mjpython)
    python spell.py --gif run.gif --out-dir runs/demo

For the real robot see real.py (same pipeline, frankapy instead of MuJoCo).

Console commands:  WORD [constraint]   |   state   |   help   |   quit
Examples:          CAT
                   CAT vowels red, consonants blue
                   STAR adjacent letters differ in colour
                   RATE never put R in the centre
                   TAR place A before T
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import domain  # noqa: E402
import goal_gen  # noqa: E402
import grid_sim  # noqa: E402  (scene.py puts sim/ on the path)
import logic  # noqa: E402
import perception  # noqa: E402
import planner  # noqa: E402
import scene  # noqa: E402


class ExecutionFailed(RuntimeError):
    pass


def need_api_key(*uses_gemini):
    if any(uses_gemini) and "GEMINI_API_KEY" not in os.environ and "GOOGLE_API_KEY" not in os.environ:
        sys.exit("GEMINI_API_KEY is not set. Export it, or use the offline options "
                 "(--offline / --perception oracle / --goal-model rules).")


def session(cfg, mem, goal_model, out: Path, commands=None, execute=None, after=None):
    """The console loop shared by the sim and the real robot.

    execute(moves) runs one command's moves and calls back mem.move after each one; it may raise
    ExecutionFailed. after(cmd_dir) runs once a command is done (images, checks); returns False
    if something is wrong. Returns True if every command worked.
    """
    commands = iter(commands) if commands else None
    n_cmd, all_ok = 0, True
    while True:
        # ---------------------------------------------------------------- command
        if commands is not None:
            line = next(commands, None)
            if line is None:
                break
            print(f"\n> {line}")
        else:
            try:
                line = input("\n> ")
            except EOFError:
                break
        line = line.strip()
        if not line:
            continue
        if line.lower() in ("quit", "exit", "q"):
            break
        if line.lower() == "state":
            print(mem.pretty())
            continue
        if line.lower() == "help":
            print(__doc__.split("Console commands:")[1])
            continue
        n_cmd += 1
        cmd_dir = out / f"cmd{n_cmd:02d}"
        try:
            word, constraint = goal_gen.parse_command(line)
            goal_gen.check_word(word, cfg["layout"]["n_cols"])
            # ------------------------------------------------------------ PDDL (goal model)
            spec = goal_model(word, constraint, mem)
            print(f"  reading: {spec.explanation}")
            print(f"  goal: {spec.goal}")
            if spec.constraints:
                print(f"  constraints: {spec.constraints}")
            if spec.extra_precondition:
                print(f"  extra precondition: {spec.extra_precondition}")
            # ------------------------------------------------------------ plan
            moves = planner.plan(spec, mem, cfg["planner"]["max_expansions"], cfg["planner"]["max_targets"])
        except (goal_gen.GoalError, logic.PDDLError, planner.PlanningError, RuntimeError) as e:
            print(f"  can't do that: {e}")
            all_ok = False
            continue
        cmd_dir.mkdir(exist_ok=True)
        (cmd_dir / "domain.pddl").write_text(domain.domain_pddl(spec.extra_precondition))
        (cmd_dir / "problem.pddl").write_text(domain.problem_pddl(mem, spec.goal, spec.constraints))
        (cmd_dir / "plan.txt").write_text("".join(f"(move {b} {a} {c})\n" for b, a, c in moves))
        (cmd_dir / "spec.json").write_text(json.dumps({"command": line, **spec.to_json()}, indent=2))

        # ---------------------------------------------------------------- act
        try:
            if execute is None:
                for i, (b, src, dst) in enumerate(moves, 1):
                    print(f"  {i:2d}. {mem.blocks[b].letter}/{mem.blocks[b].color:7s} {src:>4s} -> {dst}")
                    mem.move(b, src, dst)
            else:
                execute(moves)
        except ExecutionFailed as e:
            print(f"  FAILED: {e}\n  stopping this command; memory may no longer match the table")
            all_ok = False
        mem.save(out / "memory.json")
        print(mem.pretty())
        print(f"  word row: {mem.word()}")
        if after is not None and after(cmd_dir) is False:
            all_ok = False
    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=scene.CONFIG)
    ap.add_argument("--perception", choices=["vlm", "oracle"], default="vlm")
    ap.add_argument("--goal-model", choices=["llm", "rules"], default="llm")
    ap.add_argument("--offline", action="store_true", help="same as --perception oracle --goal-model rules")
    ap.add_argument("--commands", nargs="+", help="run these commands instead of reading the console")
    ap.add_argument("--plan-only", action="store_true", help="don't move the arm, just update memory")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--gif", help="save an animation of the whole session")
    ap.add_argument("--out-dir", default=str(HERE / "runs" / time.strftime("%Y%m%d-%H%M%S")),
                    help="images, memory.json and the PDDL of every command go here")
    args = ap.parse_args()
    if args.offline:
        args.perception, args.goal_model = "oracle", "rules"
    need_api_key(args.perception == "vlm", args.goal_model == "llm")

    cfg = scene.load_config(args.config)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    truth = scene.initial_layout(cfg)
    sim = scene.make_sim(cfg, truth, viewer=args.viewer, gif=args.gif)

    # ---------------------------------------------------------------- look once
    image = scene.render(sim)
    Image.fromarray(image).save(out / "initial.png")
    print(f"perception ({args.perception}) on {out / 'initial.png'} ...")
    look = perception.VLMPerception(cfg) if args.perception == "vlm" else perception.OraclePerception(sim, truth)
    seen = look(image)
    wrong = {c for c in set(seen) | set(truth)
             if (seen.get(c) and (seen[c].letter, seen[c].color)) != (truth.get(c) and (truth[c].letter, truth[c].color))}
    if wrong:
        print(f"  WARNING: perception differs from the sim in {sorted(wrong)}; the robot will trust its reading")
    mem = domain.WorldMemory.from_layout(cfg, seen)
    # which sim body is under each block the robot believes in (matched by cell)
    body = {b.name: truth[c].name for c, b in seen.items() if c in truth}
    print(mem.pretty())
    mem.save(out / "memory.json")

    def execute(moves):
        for i, (b, src, dst) in enumerate(moves, 1):
            tag = f"{mem.blocks[b].letter}/{mem.blocks[b].color}"
            try:
                dist = sim.pick_and_place(body[b], src, dst)
            except (grid_sim.MoveFailed, KeyError) as e:
                raise ExecutionFailed(f"move {i} ({tag} {src} -> {dst}): {e}") from e
            print(f"  {i:2d}. {tag:9s} {src:>4s} -> {dst}  ok ({dist:.0f} mm off)")
            mem.move(b, src, dst)

    def after(cmd_dir):
        Image.fromarray(scene.render(sim)).save(cmd_dir / "after.png")
        mismatch = check_against_sim(sim, mem, body, cfg)
        if mismatch:
            print(f"  WARNING: memory and sim disagree: {mismatch}")
        return not mismatch

    goal_model = goal_gen.LLMGoalGenerator(cfg) if args.goal_model == "llm" else goal_gen.RuleGoalGenerator()
    try:
        ok = session(cfg, mem, goal_model, out, args.commands,
                     execute=None if args.plan_only else execute,
                     after=None if args.plan_only else after)
    finally:
        sim.close()
    print(f"\noutputs in {out}")
    sys.exit(0 if ok else 1)


def check_against_sim(sim, mem, body, cfg):
    """Robot never re-looks; this check is only for us, using the sim's ground truth."""
    bad = []
    for b, cell in ((b, c) for c, b in mem.cells.items() if b):
        got, dist, upright, _ = sim.where(body[b])
        if got != cell or dist > cfg["motion"]["place_tolerance_mm"] or not upright:
            bad.append(f"{b}: memory {cell}, sim {got} ({dist:.0f} mm{'' if upright else ', tipped'})")
    return bad


if __name__ == "__main__":
    main()
