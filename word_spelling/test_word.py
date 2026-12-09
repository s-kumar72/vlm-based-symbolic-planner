"""Offline checks for the word-spelling planner (no sim, no API key).

    python test_word.py
"""
import goal_gen
import logic
import perception
import planner
import scene
from domain import WorldMemory

CFG = scene.load_config()


def fresh():
    return WorldMemory.from_layout(CFG, scene.initial_layout(CFG))


def run(mem, command, gen=None):
    word, constraint = goal_gen.parse_command(command)
    spec = (gen or goal_gen.RuleGoalGenerator())(word, constraint, mem)
    moves = planner.plan(spec, mem, verbose=False)
    trace = []
    for m in moves:
        mem.move(*m)
        trace.append(dict(mem.cells))
    return spec, moves, trace


def letters(mem, cells):
    return [mem.blocks[cells[c]].letter if cells[c] else None for c in scene.word_cells(CFG)]


def test_plain_word():
    mem = fresh()
    _, moves, _ = run(mem, "CAT")
    assert mem.word() == "CAT___" and len(moves) == 3


def test_colour_rule():
    mem = fresh()
    run(mem, "RATE vowels red, consonants blue")
    assert mem.word() == "RATE__"
    for c in scene.word_cells(CFG)[:4]:
        b = mem.blocks[mem.cells[c]]
        assert b.color == ("red" if b.letter in "AEIOU" else "blue"), b


def test_adjacent_differ():
    mem = fresh()
    run(mem, "CAT")
    run(mem, "STAR adjacent letters differ in colour")
    cols = [mem.blocks[mem.cells[f"w{i}"]].color for i in range(4)]
    assert mem.word() == "STAR__" and all(a != b for a, b in zip(cols, cols[1:]))


def test_never_r_in_centre_holds_on_every_state():
    mem = fresh()
    mem.move("r_blue", "bot0", "w3")          # R starts in the centre
    _, moves, trace = run(mem, "RATE never put R in the centre")
    assert mem.word() == "RATE__"
    for cells in trace:                       # every state the robot creates
        assert "R" not in [letters(mem, cells)[i] for i in (2, 3)], cells


def test_place_a_before_t():
    mem = fresh()
    _, moves, trace = run(mem, "TAR place A before T")
    first_a = next(i for i, s in enumerate(trace) if "A" in letters(mem, s))
    first_t = next(i for i, s in enumerate(trace) if "T" in letters(mem, s))
    assert first_a < first_t, moves


def test_impossible():
    try:
        run(fresh(), "ZZZ")
    except goal_gen.GoalError:
        return
    raise AssertionError("expected GoalError")


def test_progression():
    a = ("atom", ("empty", "w0"))

    class S:
        def __init__(self, v): self.v = v
        def atom(self, k): return self.v

    f = ("AMO", a, 0)
    for v, alive in ((False, True), (True, True), (True, True), (False, True), (True, False)):
        f = logic.progress(f, S(v))
        assert (f is not False) == alive


def test_llm_retry_with_fake_model():
    """The LLM back end re-asks with the parser error; feed it one bad and one good answer."""
    mem = fresh()
    good = goal_gen.RuleGoalGenerator()("CAT", "", mem)
    replies = [
        {"goal": "(and (at ?b w0)", "constraints": "", "extra_precondition": "", "explanation": "bad"},
        {"goal": good.goal, "constraints": "", "extra_precondition": "", "explanation": "ok"},
    ]
    seen = []

    class Fake:
        def generate_json(self, system, images, text, schema):
            seen.append(text)
            return replies[len(seen) - 1]

    gen = goal_gen.LLMGoalGenerator.__new__(goal_gen.LLMGoalGenerator)
    gen.max_attempts, gen.vlm = 3, Fake()
    spec = gen("CAT", "", mem)
    assert spec.explanation == "ok" and "rejected" in seen[1]


def test_perception_parse():
    raw = {"blocks": [{"row": "top", "col": 0, "letter": "c", "color": "Blue"},
                      {"row": "word", "col": 9, "letter": "A", "color": "red"},
                      {"row": "bottom", "col": 1, "letter": "E", "color": "pink"}]}
    cells, errors = perception.parse_reading(raw, CFG)
    assert cells == {"top0": ("C", "blue")} and len(errors) == 2


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for n, f in tests:
        f()
        print(f"ok  {n}")
    print(f"{len(tests)} passed")
