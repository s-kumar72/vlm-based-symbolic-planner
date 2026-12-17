"""The robot's own memory of the table, and the PDDL domain / problem built from it.

After the one perception call, the robot never looks again: WorldMemory is updated after every
pick-and-place, and each new command is planned from it.
"""
import json
import string
from pathlib import Path

import logic
import scene
from scene import Block

VOWELS = set("aeiou")

DOMAIN_PDDL = """\
(define (domain word-blocks)
  (:requirements :adl :typing :constraints)
  (:types block cell letter color)
  (:predicates
    (at ?b - block ?c - cell)          ; dynamic: block ?b sits in cell ?c
    (empty ?c - cell)                  ; dynamic
    (letter ?b - block ?l - letter)    ; static: the letter printed on ?b
    (color ?b - block ?k - color)      ; static
    (vowel ?l - letter)                ; static: a e i o u
    (word-cell ?c - cell)              ; static: w0..w5
    (storage-cell ?c - cell)           ; static: top0..top5, bot0..bot5
    (top-cell ?c - cell)
    (bottom-cell ?c - cell)
    (left-of ?c1 ?c2 - cell)           ; static: ?c1 is directly left of ?c2 in the same row
    (adjacent ?c1 ?c2 - cell))         ; static: neighbours in the same row (both orders)

  ;; Pick a block up and put it down in an empty cell.
  (:action move
    :parameters (?b - block ?from ?to - cell)
    :precondition (and (at ?b ?from) (empty ?to)%EXTRA%)
    :effect (and (at ?b ?to) (empty ?from) (not (at ?b ?from)) (not (empty ?to)))))
"""

STATIC_PREDICATES = {"letter": 2, "color": 2, "vowel": 1, "word-cell": 1, "storage-cell": 1,
                     "top-cell": 1, "bottom-cell": 1, "left-of": 2, "adjacent": 2}


class WorldMemory:
    """cells -> block name (or None), plus what each block looks like."""

    def __init__(self, cfg, cells: dict, blocks: dict):
        self.cfg = cfg
        self.cells = {c: cells.get(c) for c in scene.cell_names(cfg)}
        self.blocks = blocks                      # name -> Block

    @classmethod
    def from_layout(cls, cfg, layout: dict):
        """layout: {cell: Block}"""
        return cls(cfg, {c: b.name for c, b in layout.items()}, {b.name: b for b in layout.values()})

    def where(self, block: str) -> str:
        return next(c for c, b in self.cells.items() if b == block)

    def move(self, block, src, dst):
        if self.cells[src] != block:
            raise ValueError(f"memory says {src} holds {self.cells[src]}, not {block}")
        if self.cells[dst] is not None:
            raise ValueError(f"memory says {dst} already holds {self.cells[dst]}")
        self.cells[src], self.cells[dst] = None, block

    def word(self) -> str:
        return "".join(self.blocks[b].letter if b else "_" for b in
                       (self.cells[c] for c in scene.word_cells(self.cfg)))

    def pretty(self) -> str:
        n = self.cfg["layout"]["n_cols"]
        lines = []
        for row, label in (("top", "top "), ("w", "word"), ("bot", "bot ")):
            cells = []
            for i in range(n):
                b = self.cells[f"{row}{i}"]
                cells.append(f"{self.blocks[b].letter}/{self.blocks[b].color:<6}" if b else " " * 8)
            lines.append(f"  {label} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {"cells": self.cells,
                "blocks": {n: {"letter": b.letter, "color": b.color} for n, b in self.blocks.items()}}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, cfg, path):
        d = json.loads(Path(path).read_text())
        blocks = {n: Block(n, v["letter"], v["color"]) for n, v in d["blocks"].items()}
        return cls(cfg, d["cells"], blocks)


# ================================================================ universe + PDDL text

def universe(mem: WorldMemory) -> logic.Universe:
    cfg = mem.cfg
    cells = scene.cell_names(cfg)
    n = cfg["layout"]["n_cols"]
    objects = {
        "block": sorted(mem.blocks),
        "cell": cells,
        "letter": list(string.ascii_lowercase),
        "color": sorted(cfg["blocks"]["colors"]),
    }
    static = set()
    for b in mem.blocks.values():
        static.add(("letter", b.name, b.letter.lower()))
        static.add(("color", b.name, b.color))
    static |= {("vowel", v) for v in VOWELS}
    for row, pred in (("w", "word-cell"), ("top", "top-cell"), ("bot", "bottom-cell")):
        for i in range(n):
            static.add((pred, f"{row}{i}"))
            if row != "w":
                static.add(("storage-cell", f"{row}{i}"))
            if i + 1 < n:
                static.add(("left-of", f"{row}{i}", f"{row}{i + 1}"))
                static.add(("adjacent", f"{row}{i}", f"{row}{i + 1}"))
                static.add(("adjacent", f"{row}{i + 1}", f"{row}{i}"))
    preds = {**STATIC_PREDICATES, **logic.DYNAMIC}
    return logic.Universe(objects, static, preds)


def init_facts_pddl(mem: WorldMemory) -> list:
    """Dynamic and static init facts as PDDL strings (what the problem file and the LLM see)."""
    U = universe(mem)
    facts = [f"(at {b} {c})" for c, b in mem.cells.items() if b]
    facts += [f"(empty {c})" for c, b in mem.cells.items() if not b]
    facts += [f"({' '.join(f)})" for f in sorted(U.static)]
    return facts


def domain_pddl(extra_precondition: str = "") -> str:
    return DOMAIN_PDDL.replace("%EXTRA%", f"\n                       {extra_precondition}" if extra_precondition else "")


def problem_pddl(mem: WorldMemory, goal: str, constraints: str = "", name="spell") -> str:
    U = universe(mem)
    nl = "\n    "
    objs = nl.join(f"{' '.join(v)} - {t}" for t, v in U.objects.items())
    cons = f"\n  (:constraints {constraints})" if constraints.strip() else ""
    return f"""(define (problem {name})
  (:domain word-blocks)
  (:objects
    {objs})
  (:init
    {nl.join(init_facts_pddl(mem))})
  (:goal {goal}){cons})
"""
