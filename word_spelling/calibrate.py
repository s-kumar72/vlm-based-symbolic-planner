"""Measure where the word-task cells really are, using the robot itself (same idea as Lab 3's calibrate.py).

For each reference cell, put a block there, hand-guide the gripper (guide mode) so the fingers are
centred on the block at grasp height, and press Enter. The tool position is recorded in the
robot base frame. Results go to calibration.json, which scene.py loads automatically (both
spell.py and real.py then use these positions).

Default: the two end cells of every row (6 points); the cells in between are interpolated, so the
rows may be slightly rotated or unevenly placed. --all records all 18 cells instead.

    python calibrate.py                    # 6 points on the real robot
    python calibrate.py --all              # every cell
    python calibrate.py --from-config      # no robot: write the ideal layout from word_config.toml
                                           # (a starting file you can edit by hand)
    python calibrate.py --check            # print the loaded positions and spacing, no robot

You can also write calibration.json by hand: {"top0": [x, y, z], ...} in metres, robot base frame,
z = tool point (centre between the finger pads) at grasp height. An optional
"gripper_open_width": 0.06 sets how far real.py opens the gripper (goto_gripper, metres finger to
finger); without it [franka] gripper_open_width in word_config.toml is used.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

import scene

WHERE = {"top": "storage row FAR from the robot", "w": "WORD row (middle)", "bot": "storage row NEAR the robot"}


def reference_cells(cfg, all_cells):
    n = cfg["layout"]["n_cols"]
    if all_cells:
        return scene.cell_names(cfg)
    return [f"{row}{i}" for row in scene.ROWS for i in (0, n - 1)]


def describe(cfg, cell):
    row, col = scene.cell_row_col(cell)
    n = cfg["layout"]["n_cols"]
    side = " (robot's LEFT end)" if col == 0 else " (robot's RIGHT end)" if col == n - 1 else ""
    return f"{cell}: {WHERE[row]}, column {col}{side}"


def record(cfg, cells):
    from frankapy import FrankaArm
    fa = FrankaArm()
    fa.reset_joints()
    fa.open_gripper()
    out = {}
    for cell in cells:
        print(f"\n[{cell}] Put a block on {describe(cfg, cell)}.")
        input("Press Enter to start guide mode, then move the gripper onto the block ...")
        fa.run_guide_mode(duration=60, block=False)
        input("Fingers centred around the block at grasp height? Press Enter to record ...")
        fa.stop_skill()
        p = fa.get_pose().translation
        out[cell] = [round(float(v), 4) for v in p]
        print(f"  recorded {cell}: x={p[0]:.4f}  y={p[1]:.4f}  z={p[2]:.4f}")
        up = fa.get_pose()
        up.translation = up.translation + np.array([0.0, 0.0, 0.10])   # lift 10 cm straight up
        fa.goto_pose(up, duration=3.0)
    fa.reset_joints()
    return out


def from_config(cfg):
    cfg = dict(cfg, calibration=None)
    out = {c: [round(v, 4) for v in (*scene.cell_xy(cfg, c), scene.cell_grasp_z(cfg, c))]
           for c in scene.cell_names(cfg)}
    out["gripper_open_width"] = cfg["franka"]["gripper_open_width"]
    return out


def report(cfg, cal):
    """Print every cell and compare the spacing with word_config.toml, to catch a bad click."""
    lay, n = cfg["layout"], cfg["layout"]["n_cols"]
    print("cell      x mm     y mm     z mm   (robot base frame; x forward, y left)")
    for c in scene.cell_names(cfg):
        x, y, z = (1000 * v for v in cal[c])
        print(f"  {c:5s} {x:8.1f} {y:+8.1f} {z:8.1f}")
    warn = []
    want_len = (n - 1) * lay["cell_pitch_mm"]
    for row in scene.ROWS:
        got = 1000 * math.dist(cal[f"{row}0"][:2], cal[f"{row}{n - 1}"][:2])
        if abs(got - want_len) > 15:
            warn.append(f"row {row}: ends are {got:.0f} mm apart, config says {want_len:.0f}")
    for a, b in (("top", "w"), ("w", "bot")):
        for i in (0, n - 1):
            got = 1000 * math.dist(cal[f"{a}{i}"][:2], cal[f"{b}{i}"][:2])
            if abs(got - lay["row_spacing_mm"]) > 15:
                warn.append(f"{a}{i} -> {b}{i}: {got:.0f} mm, config says {lay['row_spacing_mm']:.0f}")
    width = cfg.get("gripper_open_width")
    if width is not None:
        # fingers close along the robot's x axis, i.e. towards the neighbouring rows
        gap = min(math.dist(cal[f"{a}{i}"][:2], cal[f"{b}{i}"][:2]) for a, b in (("top", "w"), ("w", "bot"))
                  for i in range(n))
        room = gap - cfg["blocks"]["size_mm"] / 2000 - 0.012          # neighbour's edge, ~12 mm finger
        print(f"  gripper opens to {width * 1000:.0f} mm; rows are {gap * 1000:.0f} mm apart at the closest")
        if width / 2 > room:
            warn.append(f"gripper_open_width {width * 1000:.0f} mm may hit blocks in the next row "
                        f"(keep it under about {2 * room * 1000:.0f} mm)")
        if width < cfg["blocks"]["size_mm"] / 1000 + 0.005:
            warn.append(f"gripper_open_width {width * 1000:.0f} mm is too narrow for the {cfg['blocks']['size_mm']:.0f} mm blocks")
    zs = [cal[c][2] * 1000 for c in cal]
    if max(zs) - min(zs) > 10:
        warn.append(f"grasp heights vary by {max(zs) - min(zs):.0f} mm (table not level, or a bad click?)")
    for w in warn:
        print(f"  WARNING: {w}")
    if not warn:
        print("  spacing matches word_config.toml within 15 mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="record all 18 cells, not just the row ends")
    ap.add_argument("--from-config", action="store_true", help="write the ideal layout, no robot")
    ap.add_argument("--check", action="store_true", help="just print the current calibration")
    ap.add_argument("--out", default=str(scene.CALIBRATION))
    args = ap.parse_args()

    if args.check:
        cfg = scene.load_config(calibration=args.out)
        if not cfg["calibration"]:
            sys.exit(f"no {args.out}")
        report(cfg, cfg["calibration"])
        return

    cfg = scene.load_config(calibration=None)
    raw = from_config(cfg) if args.from_config else record(cfg, reference_cells(cfg, args.all))
    out = Path(args.out)
    if not args.from_config:
        old = json.loads(out.read_text()) if out.exists() else {}
        raw["gripper_open_width"] = old.get("gripper_open_width", cfg["franka"]["gripper_open_width"])
    if out.exists() and input(f"{out} exists; overwrite? [y/N] ").strip().lower() != "y":
        sys.exit("Not saved.")
    out.write_text(json.dumps(raw, indent=2) + "\n")
    cfg["gripper_open_width"] = raw.get("gripper_open_width")
    print(f"\nSaved {out}")
    report(cfg, scene.load_calibration(cfg, out))


if __name__ == "__main__":
    main()
