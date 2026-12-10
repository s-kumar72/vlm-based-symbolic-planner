"""Word spelling on the REAL Franka through frankapy. Same pipeline as spell.py (perception once,
memory, goal model -> PDDL -> planner) but the moves go to the robot the same way as
sim/franka_real.py: joint paths planned with mink IK on the Lab 3 Panda model, then goto_joints
and goto_gripper(open width) / close_gripper. Open loop: the robot trusts its memory. Never run alone; keep a hand on
the e-stop.

Cell positions come from calibration.json (run calibrate.py first); without it the ideal
[layout] from word_config.toml is used, which is only right in the sim.

Where the blocks start (pick one):
    --image photo.jpg      overhead photo of the real table -> Gemini (the real pipeline)
    --memory memory.json   resume from a memory.json written by an earlier run
    --assume-initial       blocks are exactly as listed in [initial] of word_config.toml

    python real.py --assume-initial --goal-model rules --dry-run --commands "CAT"   # no robot
    python real.py --assume-initial --goal-model rules --sim-check --commands "CAT" "STAR adjacent letters differ in colour"
    python real.py --assume-initial --z-offset 0.05 --no-gripper --step             # no blocks, 5 cm high
    python real.py --image table.jpg --step                                         # Enter before every grip
    python real.py --image table.jpg                                                # full run
    python real.py --image table.jpg --smooth      # stream each line as one motion (no stop-and-go)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scene  # noqa: E402  (puts sim/ on the path)
import domain  # noqa: E402
import franka_real as fr  # noqa: E402
import franka_sim as fs  # noqa: E402
import goal_gen  # noqa: E402
import perception  # noqa: E402
import spell  # noqa: E402


class WordSimArm(fr.SimArm):
    """frankapy commands played on the MuJoCo Franka with the word-task table."""

    def __init__(self, cfg, layout):
        fr.DryRunArm.__init__(self)
        self.sim = scene.make_sim(cfg, layout)
        self.cfg = cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="overhead photo of the real table, read by Gemini")
    src.add_argument("--memory", help="memory.json from an earlier run")
    src.add_argument("--assume-initial", action="store_true", help="blocks as in [initial] of the config")
    ap.add_argument("--config", default=scene.CONFIG)
    ap.add_argument("--calibration", default=str(scene.CALIBRATION))
    ap.add_argument("--goal-model", choices=["llm", "rules"], default="llm")
    ap.add_argument("--commands", nargs="+", help="run these commands instead of reading the console")
    ap.add_argument("--dry-run", action="store_true", help="don't connect; print what would be sent")
    ap.add_argument("--sim-check", action="store_true", help="send the same commands to the MuJoCo Franka")
    ap.add_argument("--verbose", action="store_true", help="with --dry-run: print every command")
    ap.add_argument("--step", action="store_true", help="wait for Enter before every pick and place")
    ap.add_argument("--z-offset", type=float, default=0.0, help="raise grasp/place heights by this many metres")
    ap.add_argument("--speed", type=float, default=0.5, help="scale on joint speeds (default 0.5)")
    ap.add_argument("--no-gripper", action="store_true", help="never open/close the gripper")
    ap.add_argument("--smooth", action="store_true",
                    help="stream each straight line as one continuous motion (frankapy dynamic joint "
                         "skill) instead of several goto_joints that each stop")
    ap.add_argument("--yes", action="store_true", help="skip the 'go' confirmation")
    ap.add_argument("--out-dir", default=str(HERE / "runs" / ("real-" + time.strftime("%Y%m%d-%H%M%S"))))
    args = ap.parse_args()
    spell.need_api_key(bool(args.image), args.goal_model == "llm")
    real = not (args.dry_run or args.sim_check)

    cfg = scene.load_config(args.config, calibration=args.calibration)
    if not cfg["calibration"]:
        print(f"WARNING: no {args.calibration}; using the ideal [layout] (only right in the sim). "
              "Run calibrate.py first.")
        if real:
            sys.exit("Refusing to move the real robot without a calibration.")
    width = cfg["gripper_open_width"]
    if width is not None and not 0.045 <= width <= 0.08:
        sys.exit(f"gripper_open_width {width} m must be between 0.045 (40 mm block + margin) and 0.08")
    print("gripper opens with " + (f"goto_gripper({width:.3f})" if width is not None else "open_gripper()"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- where the blocks are
    if args.image:
        img = np.array(Image.open(args.image).convert("RGB"))
        Image.fromarray(img).save(out / "initial.jpg")
        print(f"perception (Gemini) on {args.image} ...")
        mem = domain.WorldMemory.from_layout(cfg, perception.VLMPerception(cfg)(img))
    elif args.memory:
        mem = domain.WorldMemory.load(cfg, args.memory)
    else:
        mem = domain.WorldMemory.from_layout(cfg, scene.initial_layout(cfg))
    print(mem.pretty())
    if real and not args.yes and input("Is that what is on the table? [y/N] ").strip().lower() != "y":
        sys.exit("Fix the table (or the memory) first.")
    mem.save(out / "memory.json")

    print("where the robot thinks each cell is (x forward, y left, z grasp height; mm from the base):")
    for c in scene.cell_names(cfg):
        x, y = scene.cell_xy(cfg, c)
        print(f"  {c:5s} x {x * 1000:6.1f}  y {y * 1000:+6.1f}  z {scene.cell_grasp_z(cfg, c) * 1000:5.1f}")

    # ---------------------------------------------------------------- motion planner + arm
    mp = fr.MotionPlanner(cfg, args.z_offset)
    mp.place_xy = lambda c: scene.cell_xy(cfg, c)
    mp.grasp_z = lambda c: scene.cell_grasp_z(cfg, c) + args.z_offset
    mp.thin = not args.smooth          # smooth mode streams the dense path
    streamer = None

    if args.sim_check:
        layout = {c: mem.blocks[b] for c, b in mem.cells.items() if b}
        arm = WordSimArm(cfg, layout)
    elif args.dry_run:
        arm = fr.DryRunArm(args.verbose)
    else:
        print("\nAbout to move the REAL robot.")
        print("  - a partner is present with a hand on the e-stop")
        print(f"  - cells from {args.calibration}")
        print(f"  - z offset {args.z_offset:.3f} m, speed {args.speed:.2f}, gripper {'OFF' if args.no_gripper else 'on'}"
              + (f", opens to {width * 1000:.0f} mm" if width is not None and not args.no_gripper else ""))
        if not args.yes and input("Type 'go' to start: ").strip().lower() != "go":
            sys.exit("Aborted.")
        from frankapy import FrankaArm
        arm = FrankaArm()
        if args.smooth:
            streamer = fr.FrankapyStreamer(arm)

    arm.reset_joints()
    arm.goto_joints(list(fs.HOME_Q), duration=4.0)
    if not args.no_gripper:
        fr.open_to(arm, width)

    def execute(moves):
        # plan every joint path of this command before anything moves, so IK problems show up first
        q, jobs = np.array(arm.get_joints(), float), []
        try:
            for b, a, c in moves:
                steps, q = mp.pick_and_place(q, a, c)
                jobs.append((b, a, c, steps))
        except RuntimeError as e:
            raise spell.ExecutionFailed(f"motion planning: {e}") from e
        if real and hasattr(arm, "is_joints_in_collision_with_boxes"):
            bad = [(b, a, c) for b, a, c, steps in jobs for s in steps if s[0] == "move"
                   for qq in s[1] if arm.is_joints_in_collision_with_boxes([float(v) for v in qq])]
            if bad:
                raise spell.ExecutionFailed(f"nothing was run: moves {sorted(set(bad))} go into frankapy's virtual walls")
        for i, (b, a, c, steps) in enumerate(jobs, 1):
            print(f"  {i:2d}. {mem.blocks[b].letter}/{mem.blocks[b].color:7s} {a:>4s} -> {c}")
            try:
                if args.smooth:
                    fr.stream_steps(arm, steps, args.speed, step=args.step and real, gripper=not args.no_gripper,
                                    open_width=width, streamer=streamer)
                else:
                    fr.run_steps(arm, steps, args.speed, step=args.step and real, gripper=not args.no_gripper,
                                 open_width=width)
            except (RuntimeError, KeyboardInterrupt) as e:
                raise spell.ExecutionFailed(str(e) or "stopped by the operator; the robot is left where it is") from e
            mem.move(b, a, c)
        arm.goto_joints(list(fs.HOME_Q), duration=4.0)

    def after(cmd_dir):
        if not args.sim_check:
            return True
        Image.fromarray(scene.render(arm.sim)).save(cmd_dir / "after.png")
        bad = spell.check_against_sim(arm.sim, mem, {b: b for b in mem.blocks}, cfg)
        print("  SIM CHECK " + ("PASSED" if not bad else f"FAILED: {bad}"))
        return not bad

    goal_model = goal_gen.LLMGoalGenerator(cfg) if args.goal_model == "llm" else goal_gen.RuleGoalGenerator()
    ok = spell.session(cfg, mem, goal_model, out, args.commands, execute=execute, after=after)
    if hasattr(arm, "n_moves"):
        print(f"\n{arm.n_moves} goto_joints, {arm.n_grips} gripper commands, about {arm.total_time / 60:.1f} min of motion")
    print(f"outputs in {out}  (resume later with --memory {out / 'memory.json'})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
