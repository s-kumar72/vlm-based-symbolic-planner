"""Table layout and MuJoCo scene for the word-spelling task.

Cells:  w0..w5 (word row), top0..top5 and bot0..bot5 (storage rows). See word_config.toml.
Blocks: lettered, coloured cubes. Each letter is drawn onto the cube with a texture made by PIL.
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

HERE = Path(__file__).parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "sim"))
import franka_sim  # noqa: E402
import grid_sim  # noqa: E402

CONFIG = HERE / "word_config.toml"
ROWS = ("top", "w", "bot")          # image top -> bottom
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


CALIBRATION = HERE / "calibration.json"


def load_config(path=CONFIG, calibration=CALIBRATION) -> dict:
    """calibration: robot-frame cell positions from calibrate.py. Used when the file exists
    (pass None to ignore it); otherwise cells come from [layout]."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    # grid_sim.GridSim reads cfg["robot"], cfg["motion"] and cfg["cubes"]["size_mm"]
    cfg["robot"] = cfg["franka"]
    cfg["cubes"] = cfg["blocks"]
    cfg["calibration"] = None
    cfg["gripper_open_width"] = cfg["franka"].get("gripper_open_width")
    if calibration and Path(calibration).exists():
        cfg["calibration"] = load_calibration(cfg, calibration)
        width = json.loads(Path(calibration).read_text()).get("gripper_open_width")
        if width is not None:
            cfg["gripper_open_width"] = float(width)
        print(f"cell positions from {calibration}")
    return cfg


def load_calibration(cfg, path) -> dict:
    """{cell: [x, y, z]} in metres, robot base frame, z = tool point at grasp height.
    Each row needs at least its two end cells; cells in between are interpolated.
    Optional "gripper_open_width": finger-to-finger opening in metres for goto_gripper (real.py)."""
    raw = json.loads(Path(path).read_text())
    n = cfg["layout"]["n_cols"]
    cal = {}
    for row in ROWS:
        known = {i: np.array(raw[f"{row}{i}"], float) for i in range(n) if f"{row}{i}" in raw}
        if not {0, n - 1} <= set(known):
            raise ValueError(f"{path}: row '{row}' needs at least {row}0 and {row}{n - 1}")
        idx = sorted(known)
        for i in range(n):
            lo = max(k for k in idx if k <= i)
            hi = min(k for k in idx if k >= i)
            t = 0.0 if hi == lo else (i - lo) / (hi - lo)
            cal[f"{row}{i}"] = (1 - t) * known[lo] + t * known[hi]
    return cal


# ================================================================ cells

def cell_names(cfg) -> list:
    n = cfg["layout"]["n_cols"]
    return [f"{row}{i}" for row in ROWS for i in range(n)]


def word_cells(cfg) -> list:
    return [f"w{i}" for i in range(cfg["layout"]["n_cols"])]


def cell_row_col(cell: str):
    for row in ROWS:
        if cell.startswith(row) and cell[len(row):].isdigit():
            return row, int(cell[len(row):])
    raise ValueError(f"unknown cell {cell!r}")


def cell_xy(cfg, cell: str):
    """World (x, y) of a cell centre in metres (calibrated if calibration.json was loaded)."""
    if cfg.get("calibration"):
        x, y, _ = cfg["calibration"][cell]
        return float(x), float(y)
    lay = cfg["layout"]
    row, col = cell_row_col(cell)
    dx = {"top": 1, "w": 0, "bot": -1}[row] * lay["row_spacing_mm"]
    y = ((lay["n_cols"] - 1) / 2 - col) * lay["cell_pitch_mm"]
    return (lay["word_row_x_mm"] + dx) / 1000, y / 1000


def cell_grasp_z(cfg, cell: str):
    """Tool-point height for grasping a block in this cell (calibrated z, else [franka])."""
    if cfg.get("calibration"):
        return float(cfg["calibration"][cell][2])
    return (cfg["robot"]["table_top_mm"] + cfg["robot"]["grasp_height_mm"]) / 1000


# ================================================================ blocks

@dataclass(frozen=True)
class Block:
    name: str       # e.g. "a_red", "a_red_2"
    letter: str     # upper case
    color: str


def make_block_names(entries):
    """[(letter, color), ...] -> [Block, ...] with unique names (a_red, a_red_2, ...)."""
    seen, out = {}, []
    for letter, color in entries:
        base = f"{letter.lower()}_{color.lower()}"
        seen[base] = seen.get(base, 0) + 1
        name = base if seen[base] == 1 else f"{base}_{seen[base]}"
        out.append(Block(name, letter.upper(), color.lower()))
    return out


def initial_layout(cfg) -> dict:
    """Ground-truth starting arrangement {cell: Block} from [initial] (only the sim uses this)."""
    cells = sorted(cfg["initial"], key=cell_names(cfg).index)
    entries = []
    for c in cells:
        letter, color = cfg["initial"][c].split()
        entries.append((letter, color))
    return dict(zip(cells, make_block_names(entries)))


def _texture(cfg, block: Block, out_dir: Path) -> Path:
    rgba = cfg["blocks"]["colors"][block.color]
    bg = tuple(int(255 * v) for v in rgba[:3])
    img = Image.new("RGB", (128, 128), bg)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 92) if Path(FONT).exists() else ImageFont.load_default(92)
    text_color = (20, 20, 20) if block.color == "yellow" else (255, 255, 255)
    d.text((64, 66), block.letter, fill=text_color, font=font, anchor="mm")
    # the cube's top face shows the image turned 90 deg; pre-rotate so letters read upright
    # in the overhead image (robot at the bottom)
    path = out_dir / f"{block.letter}_{block.color}.png"
    img.rotate(-90).save(path)
    return path


# ================================================================ scene

def build_scene(cfg, layout: dict, name="word_scene.xml") -> Path:
    """layout: {cell: Block}. Writes the MJCF next to the Franka model and returns its path."""
    robot = franka_sim.FRANKA
    out_dir = robot["dir"]
    tex_dir = out_dir / "word_textures"
    tex_dir.mkdir(exist_ok=True)
    half = cfg["blocks"]["size_mm"] / 2000
    top = cfg["robot"]["table_top_mm"] / 1000
    grp = robot["scene_group"]
    pitch = cfg["layout"]["cell_pitch_mm"] / 1000

    assets, world = [], []
    for kind in sorted({(b.letter, b.color) for b in layout.values()}):
        blk = Block("", *kind)
        path = _texture(cfg, blk, tex_dir)
        tname = f"tex_{kind[0]}_{kind[1]}"
        assets.append(f'<texture name="{tname}" type="cube" file="{path.resolve()}"/>')
        assets.append(f'<material name="mat_{kind[0]}_{kind[1]}" texture="{tname}"/>')

    # cell pads: storage cells light grey, word cells pale yellow, plus a dark line under the word row
    for cell in cell_names(cfg):
        x, y = cell_xy(cfg, cell)
        rgba = "0.98 0.93 0.70 1" if cell.startswith("w") else "0.85 0.85 0.85 1"
        s = pitch / 2 - 0.004
        world.append(f'<geom name="pad_{cell}" type="box" group="{grp}" contype="0" conaffinity="0" '
                     f'pos="{x:.4f} {y:.4f} {top + 0.0003:.4f}" size="{s:.4f} {s:.4f} 0.0003" rgba="{rgba}"/>')
    for cell, b in layout.items():
        x, y = cell_xy(cfg, cell)
        world.append(
            f'<body name="{grid_sim.body_name(b.name)}" pos="{x:.4f} {y:.4f} {top + half + 0.001:.4f}">'
            f'<freejoint/><geom type="box" group="{grp}" size="{half} {half} {half}" '
            f'material="mat_{b.letter}_{b.color}" mass="{cfg["blocks"]["mass_kg"]}" '
            f'friction="{cfg["blocks"]["friction"]} 0.01 0.001"/></body>')

    cx = cfg["layout"]["word_row_x_mm"] / 1000
    # overhead: robot at the bottom of the image, word row read left to right
    world.append(f'<body name="table_centre" pos="{cx:.4f} 0 {top:.4f}"/>')
    world.append(f'<camera name="overhead" pos="{cx:.4f} 0 0.72" xyaxes="0 -1 0 1 0 0" fovy="30"/>')
    # from the robot's right, looking across the table (used for --gif)
    world.append(f'<camera name="grid_cam" mode="targetbody" target="table_centre" pos="0.05 -0.70 0.80" fovy="38"/>')

    nl = "\n    "
    xml = f"""<mujoco model="franka word scene">
  <include file="{robot['include']}"/>
  <option timestep="0.002" cone="elliptic" impratio="10"/>
  <visual><headlight diffuse="0.35 0.35 0.35" ambient="0.35 0.35 0.35" specular="0 0 0"/><global offwidth="1280" offheight="960"/></visual>
  <asset>
    {nl.join(assets)}
  </asset>
  <worldbody>
    {nl.join(world)}
  </worldbody>
</mujoco>
"""
    path = out_dir / name
    path.write_text(xml)
    return path


def render(sim, camera="overhead", hide_robot=True, size=(720, 960)) -> np.ndarray:
    """Image from the running sim. hide_robot shows only the table, as the perception photo."""
    opt = mujoco.MjvOption()
    if hide_robot:
        opt.geomgroup[:] = 0
        for g in franka_sim.FRANKA["snapshot_groups"]:
            opt.geomgroup[g] = 1
    r = mujoco.Renderer(sim.m, *size)
    r.update_scene(sim.d, camera=camera, scene_option=opt)
    img = r.render().copy()
    r.close()
    return img


def make_sim(cfg, layout: dict, viewer=False, gif=None) -> "grid_sim.GridSim":
    """Franka GridSim on the word-spelling table (reuses the MVP's IK and pick-and-place)."""
    placement = {b.name: c for c, b in layout.items()}
    return grid_sim.GridSim(cfg, franka_sim.FRANKA, placement, viewer=viewer, gif=gif,
                            scene_path=build_scene(cfg, layout),
                            place_xy_fn=lambda c: cell_xy(cfg, c),
                            places=cell_names(cfg))
