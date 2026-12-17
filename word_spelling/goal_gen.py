"""Command ("CAT", "vowels red, consonants blue") -> PDDL goal, PDDL3 constraints, extra precondition.

Two back ends:
  LLMGoalGenerator   asks a Gemini model (client from gemini_client.py). The PDDL
                     it writes is parsed and checked; on an error it is asked again with the
                     error message (up to [goal_model] max_attempts).
  RuleGoalGenerator  offline fallback for a few common phrasings, for testing without an API key.

The init facts always come from the robot's memory (domain.py), never from the model, so the
model can't invent blocks. The model only writes what the user asked for.
"""
import re
import sys
from pathlib import Path

from pydantic import BaseModel

import domain
import gemini_client
import logic
import planner
import scene

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gemini-robotics-er2"))


class GoalError(RuntimeError):
    pass


def parse_command(line: str):
    """'cat vowels red' -> ('CAT', 'vowels red'). Raises GoalError on a bad word."""
    line = line.strip()
    m = re.match(r"^([A-Za-z]+)\s*[:,;|-]?\s*(.*)$", line)
    if not m:
        raise GoalError("start the command with the word to spell, e.g.  CAT vowels red, consonants blue")
    word, constraint = m.group(1).upper(), m.group(2).strip()
    return word, constraint


def check_word(word: str, n_cols: int):
    if not (3 <= len(word) <= n_cols):
        raise GoalError(f"the word must have 3 to {n_cols} letters, got {word!r}")


# ================================================================ sanity check shared by both back ends

def validate(spec: planner.Spec, mem, word: str):
    """Parse + ground everything and make sure the goal really spells `word` in the word row."""
    comp = planner.compile_spec(spec, mem)
    targets = planner.find_targets(comp, mem, k=20)
    if not targets:
        raise GoalError("no arrangement of the available blocks satisfies this goal "
                        "(the blocks on the table may not have the letters/colours it asks for)")
    for t in targets:
        row = "".join(mem.blocks[t[c]].letter if t[c] else "_" for c in scene.word_cells(mem.cfg))
        if row.strip("_") != word:
            raise GoalError(f"the goal allows the word row to read '{row}', which isn't '{word}' "
                            f"(word cells outside the word must be empty, and the word must be contiguous)")
    return comp


# ================================================================ LLM back end

SYSTEM = """\
You write PDDL for a robot arm that spells words with lettered, coloured blocks.

Domain (fixed, do not repeat it):
{domain}
Table, seen from above (robot at the bottom):
  top0  top1  top2  top3  top4  top5     storage row
  w0    w1    w2    w3    w4    w5       word row, read left to right
  bot0  bot1  bot2  bot3  bot4  bot5     storage row
Letters are the objects a..z, colours are: {colors}. Block names look like c_blue, a_red_2.

Write:
- "goal": one PDDL goal formula for the final state. Unless the user says otherwise, the word starts
  at w0 and every other word cell is (empty ...). Refer to blocks by their letter/colour with
  (exists (?b - block) ...), never by block name, so the planner can choose any suitable block.
  Requirements about the final word (colours of letters, adjacent colours, ...) go in the goal.
- "constraints": PDDL3 trajectory constraints, only for requirements about the process, which must
  hold in every state the robot passes through or about the order of placements. Use
  (always f), (sometime f), (at-most-once f), (sometime-before f g) [if f ever holds, g held
  earlier], (sometime-after f g), (at end f). "" if there are none.
- "extra_precondition": an extra condition on every move, a formula over ?b ?from ?to (the block and
  the two cells) evaluated before the move. "" if there is none.
- "explanation": one sentence on how you read the request.
Use only the predicates in the domain, plus and/or/not/imply/exists/forall/=. Typed variables like
(?b - block ?c - cell). The middle of the word row is w2 and w3.

Examples:
word CAT, no constraint:
  goal (and (exists (?b - block) (and (at ?b w0) (letter ?b c))) (exists (?b - block) (and (at ?b w1) (letter ?b a)))
            (exists (?b - block) (and (at ?b w2) (letter ?b t))) (empty w3) (empty w4) (empty w5))
"vowels red, consonants blue": add to the goal
  (forall (?b - block ?c - cell ?l - letter) (imply (and (at ?b ?c) (word-cell ?c) (letter ?b ?l))
          (and (imply (vowel ?l) (color ?b red)) (imply (not (vowel ?l)) (color ?b blue)))))
"adjacent letters differ in colour": add to the goal
  (forall (?b1 ?b2 - block ?c1 ?c2 - cell) (imply (and (at ?b1 ?c1) (at ?b2 ?c2) (word-cell ?c1) (left-of ?c1 ?c2))
          (not (exists (?k - color) (and (color ?b1 ?k) (color ?b2 ?k))))))
"never put R in the centre": constraints
  (always (not (exists (?b - block ?c - cell) (and (at ?b ?c) (letter ?b r) (or (= ?c w2) (= ?c w3))))))
"place the A before the T": constraints
  (sometime-before (exists (?b - block ?c - cell) (and (at ?b ?c) (word-cell ?c) (letter ?b t)))
                   (exists (?b - block ?c - cell) (and (at ?b ?c) (word-cell ?c) (letter ?b a))))
"don't slide blocks along the word row": extra_precondition (not (and (word-cell ?from) (word-cell ?to)))
"""


class GoalReply(BaseModel):
    goal: str
    constraints: str
    extra_precondition: str
    explanation: str


class LLMGoalGenerator:
    def __init__(self, cfg):
        m = cfg["goal_model"]
        self.max_attempts = m["max_attempts"]
        self.vlm = gemini_client.make_client(m)        # SDK, or plain REST on Python 3.8

    def __call__(self, word, constraint, mem) -> planner.Spec:
        system = SYSTEM.format(domain=domain.domain_pddl(), colors=", ".join(sorted(mem.cfg["blocks"]["colors"])))
        state = "\n".join(domain.init_facts_pddl(mem))
        user = (f"Current state (init facts):\n{state}\n\nWord to spell: {word}\n"
                f"User's constraint: {constraint or '(none)'}")
        feedback = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                raw = self.vlm.generate_json(system, [], user + feedback, GoalReply)
            except (ValueError, KeyError) as e:      # unparsable / empty answer
                print(f"  [goal model {attempt}] bad response: {e}", file=sys.stderr)
                last = e
                continue
            spec = planner.Spec(goal=raw["goal"], constraints=raw.get("constraints", ""),
                                extra_precondition=raw.get("extra_precondition", ""),
                                explanation=raw.get("explanation", ""), word=word)
            try:
                validate(spec, mem, word)
                return spec
            except (logic.PDDLError, planner.PlanningError, GoalError) as e:
                print(f"  [goal model {attempt}] rejected: {e}", file=sys.stderr)
                feedback = (f"\n\nYour previous answer was rejected.\ngoal: {spec.goal}\n"
                            f"constraints: {spec.constraints}\nextra_precondition: {spec.extra_precondition}\n"
                            f"Error: {e}\nFix it.")
                last = e
        raise GoalError(f"the goal model gave no usable PDDL in {self.max_attempts} tries: {last}")


# ================================================================ rule back end (offline)

COLOR_WORDS = {"red", "blue", "green", "yellow"}
L = lambda cell, letter: f"(exists (?b - block) (and (at ?b {cell}) (letter ?b {letter})))"


class RuleGoalGenerator:
    """Understands a handful of phrasings; anything else is an error (use the LLM back end)."""

    def __call__(self, word, constraint, mem) -> planner.Spec:
        n = mem.cfg["layout"]["n_cols"]
        text = constraint.lower().replace("colour", "color")
        clauses = [c.strip() for c in re.split(r"[,;.]|\band\b", text) if c.strip()]
        start = 0
        goal_extra, cons, pre, used = [], [], [], []

        for c in clauses:
            if re.search(r"\b(centered|centred|in the (middle|center|centre))\b", c) and not re.search(r"never|don'?t|not\b", c):
                start = (n - len(word)) // 2
            elif m := re.search(r"start(?:ing)? at (?:cell |position |w)?(\d)", c):
                start = int(m.group(1))
            elif m := re.search(r"vowels? (?:are |in |should be |must be )?(\w+)", c):
                col = self._color(m.group(1))
                goal_extra.append(self._letter_class("(vowel ?l)", col))
            elif m := re.search(r"consonants? (?:are |in |should be |must be )?(\w+)", c):
                col = self._color(m.group(1))
                goal_extra.append(self._letter_class("(not (vowel ?l))", col))
            elif re.search(r"adjacent|neighbou?r|next to each other|no two", c) and re.search(r"differ|different|same|alternat", c):
                goal_extra.append("(forall (?b1 ?b2 - block ?c1 ?c2 - cell) (imply (and (at ?b1 ?c1) (at ?b2 ?c2) "
                                  "(word-cell ?c1) (left-of ?c1 ?c2)) (not (exists (?k - color) "
                                  "(and (color ?b1 ?k) (color ?b2 ?k))))))")
            elif m := re.search(r"(?:all|every|only)(?: the)?(?: letters| blocks)?(?: are| in| be)? (\w+)(?: blocks| letters)?$", c):
                col = self._color(m.group(1))
                goal_extra.append(f"(forall (?b - block ?c - cell) (imply (and (at ?b ?c) (word-cell ?c)) (color ?b {col})))")
            elif m := re.search(r"never (?:put|place|move|let)? ?(?:the )?([a-z])\b.*?(?:in|at|on|into) (?:the )?(cent(?:er|re)|middle|w\d|position \d|cell \d)", c):
                letter, where = m.group(1), m.group(2)
                cells = ["w2", "w3"] if where.startswith(("cent", "middle")) else [f"w{where[-1]}"]
                ors = " ".join(f"(= ?c {x})" for x in cells)
                cons.append(f"(always (not (exists (?b - block ?c - cell) (and (at ?b ?c) (letter ?b {letter}) (or {ors})))))")
            elif m := re.search(r"(?:place|put)?\s*(?:the )?([a-z])\b(?: block)? (?:before|ahead of) (?:the )?([a-z])\b", c):
                first, second = m.group(1), m.group(2)
                inword = lambda x: f"(exists (?b - block ?c - cell) (and (at ?b ?c) (word-cell ?c) (letter ?b {x})))"
                cons.append(f"(sometime-before {inword(second)} {inword(first)})")
            elif re.search(r"don'?t (?:slide|move).*(?:along|within|inside) the word", c):
                pre.append("(not (and (word-cell ?from) (word-cell ?to)))")
            else:
                raise GoalError(f"the offline rule parser doesn't understand '{c}' (use --goal-model llm)")
            used.append(c)

        if start + len(word) > n:
            raise GoalError(f"'{word}' doesn't fit when starting at w{start}")
        parts = [L(f"w{start + i}", ch.lower()) for i, ch in enumerate(word)]
        parts += [f"(empty w{i})" for i in range(n) if not start <= i < start + len(word)]
        goal = "(and " + " ".join(parts + goal_extra) + ")"
        spec = planner.Spec(goal=goal, constraints=("(and " + " ".join(cons) + ")") if cons else "",
                            extra_precondition=pre[0] if pre else "",
                            explanation=f"rules: {'; '.join(used) or 'spell the word'}", word=word)
        validate(spec, mem, word)
        return spec

    @staticmethod
    def _color(w):
        if w not in COLOR_WORDS:
            raise GoalError(f"unknown colour '{w}'")
        return w

    @staticmethod
    def _letter_class(cond, col):
        return (f"(forall (?b - block ?c - cell ?l - letter) (imply (and (at ?b ?c) (word-cell ?c) "
                f"(letter ?b ?l) {cond}) (color ?b {col})))")
