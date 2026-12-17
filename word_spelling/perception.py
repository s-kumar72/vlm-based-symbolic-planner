"""One look at the table: overhead image -> which lettered, coloured block is in which cell.

    VLMPerception     Gemini Robotics-ER (reuses ask_until_agree from gemini-robotics-er2/vlm.py:
                      votes until two answers match; client from gemini_client.py).
    OraclePerception  reads the sim's ground truth instead; for testing without an API key.
"""
import sys
from io import BytesIO
from pathlib import Path
from typing import List, Tuple

from PIL import Image
from pydantic import BaseModel

import gemini_client
import scene

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gemini-robotics-er2"))

ROW_WORDS = {"top": "top", "word": "w", "bottom": "bot"}


class SeenBlock(BaseModel):
    row: str        # "top" | "word" | "bottom"
    col: int
    letter: str
    color: str


class TableReading(BaseModel):
    blocks: List[SeenBlock]


def prompt(cfg) -> Tuple[str, str]:
    n = cfg["layout"]["n_cols"]
    colors = ", ".join(sorted(cfg["blocks"]["colors"]))
    system = f"""\
You read an overhead photo of a table with lettered cube blocks.
The table has three rows of {n} square cells each:
  "top"    - the upper row in the image (storage)
  "word"   - the middle row (the word is built here)
  "bottom" - the lower row in the image (storage)
Columns are numbered 0 to {n - 1} from left to right in the image.
Each cell holds at most one block. Many cells are empty.
For every block, report its row, column, the single capital letter printed on its top face,
and its colour, which is one of: {colors}."""
    return system, "Read every block on the table."


def parse_reading(raw: dict, cfg) -> Tuple[dict, list]:
    """-> ({cell: (letter, color)}, errors)."""
    n = cfg["layout"]["n_cols"]
    colors = set(cfg["blocks"]["colors"])
    out, errors = {}, []
    for b in raw.get("blocks", []):
        row = ROW_WORDS.get(str(b.get("row", "")).strip().lower())
        col, letter = b.get("col"), str(b.get("letter", "")).strip().upper()
        color = str(b.get("color", "")).strip().lower()
        if row is None or not isinstance(col, int) or not 0 <= col < n:
            errors.append(f"bad cell {b.get('row')!r}/{col!r}")
            continue
        if len(letter) != 1 or not letter.isalpha():
            errors.append(f"bad letter {letter!r}")
            continue
        if color not in colors:
            errors.append(f"unknown colour {color!r}")
            continue
        cell = f"{row}{col}"
        if cell in out:
            errors.append(f"two blocks reported in {cell}")
            continue
        out[cell] = (letter, color)
    if not out:
        errors.append("no blocks reported")
    return out, errors


def to_layout(cells: dict) -> dict:
    """{cell: (letter, color)} -> {cell: Block} with unique block names."""
    ordered = sorted(cells, key=lambda c: (scene.ROWS.index(scene.cell_row_col(c)[0]), scene.cell_row_col(c)[1]))
    return dict(zip(ordered, scene.make_block_names(cells[c] for c in ordered)))


def jpeg(img) -> bytes:
    buf = BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=92)
    return buf.getvalue()


class VLMPerception:
    def __init__(self, cfg):
        import vlm
        self.vlm_mod = vlm
        self.cfg = cfg
        p = cfg["perception"]
        self.client = gemini_client.make_client(p)     # SDK, or plain REST on Python 3.8

    def __call__(self, image) -> dict:
        system, user = prompt(self.cfg)
        vcfg = {"model": {"votes": self.cfg["perception"]["votes"], "max_attempts": self.cfg["perception"]["max_attempts"]}}

        def parse(raw):
            cells, errors = parse_reading(raw, self.cfg)
            return {c: list(v) for c, v in sorted(cells.items())}, errors

        cells = self.vlm_mod.ask_until_agree(self.client, vcfg, system, user, jpeg(image),
                                             TableReading, parse, "table")
        return to_layout({c: tuple(v) for c, v in cells.items()})


class OraclePerception:
    """Ground truth from the sim (where each block body actually is)."""

    def __init__(self, sim, true_layout):
        self.sim, self.true = sim, true_layout

    def __call__(self, image=None) -> dict:
        cells = {}
        for b in self.true.values():
            cell, dist, upright, _ = self.sim.where(b.name)
            cells[cell] = (b.letter, b.color)
        return to_layout(cells)
