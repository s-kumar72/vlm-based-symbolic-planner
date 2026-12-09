"""PDDL formulas for the word domain: parse, ground, evaluate, and progress PDDL3 / LTL constraints.

Goals are ordinary PDDL (ADL) formulas:  and or not imply exists forall =  plus predicates.
Trajectory constraints use PDDL3 modal operators, plus a few LTLf ones:

    (always f)  (sometime f)  (at-most-once f)  (sometime-before f g)  (sometime-after f g)
    (at end f)  (next f)  (until f g)  (eventually f)

Constraints are compiled on the fly into an automaton by *formula progression*: the automaton
state is the formula that is still left to satisfy. The planner searches over
(world state, automaton state) pairs, so a constraint such as
(always (not (exists (?b) (and (at ?b w2) (letter ?b R))))) is checked on every state of the plan,
not just the last one.

Grounded formulas are nested tuples over dynamic atoms only (static facts are folded away):
    True | False | ("atom", ("at", b, c)) | ("not", f) | ("and", fs) | ("or", fs)
    temporal: ("G", f) ("F", f) ("X", f) ("U", f, g) ("AMO", f, phase) ("SB", f, g)
"""
from itertools import product

DYNAMIC = {"at": 2, "empty": 1}


class PDDLError(ValueError):
    pass


# ================================================================ s-expressions

def tokenize(text: str) -> list:
    out = []
    for line in text.splitlines():
        line = line.split(";", 1)[0]
        out += line.replace("(", " ( ").replace(")", " ) ").split()
    return out


def parse_sexpr(text: str):
    toks = tokenize(text)
    if not toks:
        raise PDDLError("empty formula")
    pos = 0

    def read():
        nonlocal pos
        if pos >= len(toks):
            raise PDDLError("unbalanced parentheses (missing ')')")
        t = toks[pos]
        pos += 1
        if t == "(":
            lst = []
            while pos < len(toks) and toks[pos] != ")":
                lst.append(read())
            if pos >= len(toks):
                raise PDDLError("unbalanced parentheses (missing ')')")
            pos += 1
            return lst
        if t == ")":
            raise PDDLError("unexpected ')'")
        return t.lower()

    expr = read()
    if pos != len(toks):
        raise PDDLError(f"extra text after the formula: {' '.join(toks[pos:pos + 5])}")
    return expr


def to_text(e) -> str:
    return "(" + " ".join(to_text(x) for x in e) + ")" if isinstance(e, list) else e


def parse_vars(lst):
    """[?a ?b - block ?c - cell] -> [("?a","block"), ("?b","block"), ("?c","cell")]."""
    out, pending = [], []
    i = 0
    while i < len(lst):
        t = lst[i]
        if t == "-":
            if i + 1 >= len(lst) or pending == []:
                raise PDDLError(f"bad variable list {to_text(lst)}")
            out += [(v, lst[i + 1]) for v in pending]
            pending, i = [], i + 2
            continue
        if not isinstance(t, str) or not t.startswith("?"):
            raise PDDLError(f"bad variable {to_text(t) if isinstance(t, list) else t!r} in {to_text(lst)}")
        pending.append(t)
        i += 1
    out += [(v, None) for v in pending]
    return out


# ================================================================ domain knowledge

class Universe:
    """Objects, static facts and predicate signatures of one planning problem."""

    def __init__(self, objects: dict, static: set, predicates: dict):
        self.objects = objects            # type -> [names]
        self.static = static              # {("letter", "a_red", "a"), ...}
        self.predicates = predicates      # name -> arity (static + dynamic)
        self.all_objects = sorted({o for v in objects.values() for o in v})

    def domain_of(self, typ):
        if typ is None or typ == "object":
            return self.all_objects
        if typ not in self.objects:
            raise PDDLError(f"unknown type '{typ}' (types: {', '.join(self.objects)})")
        return self.objects[typ]


# ================================================================ grounding

def _and(fs):
    out = []
    for f in fs:
        if f is False:
            return False
        if f is True:
            continue
        if isinstance(f, tuple) and f[0] == "and":
            out += f[1]
        else:
            out.append(f)
    if not out:
        return True
    return out[0] if len(out) == 1 else ("and", tuple(dict.fromkeys(out)))


def _or(fs):
    out = []
    for f in fs:
        if f is True:
            return True
        if f is False:
            continue
        if isinstance(f, tuple) and f[0] == "or":
            out += f[1]
        else:
            out.append(f)
    if not out:
        return False
    return out[0] if len(out) == 1 else ("or", tuple(dict.fromkeys(out)))


def _not(f):
    if f is True or f is False:
        return not f
    if f[0] == "not":
        return f[1]
    return ("not", f)


STATE_OPS = {"and", "or", "not", "imply", "exists", "forall", "="}
TEMPORAL_OPS = {"always", "sometime", "eventually", "at-most-once", "sometime-before",
                "sometime-after", "at", "next", "until"}


def ground(e, U: Universe, b=None, temporal=False):
    """Expression (from parse_sexpr) -> grounded formula. temporal=True allows PDDL3 operators."""
    b = b or {}
    if isinstance(e, str):
        raise PDDLError(f"expected a formula, got '{e}'")
    if not e:
        return True                     # () is an empty conjunction
    op, args = e[0], e[1:]
    if isinstance(op, list):
        raise PDDLError(f"formula can't start with a list: {to_text(e)}")
    g = lambda x, bb=b: ground(x, U, bb, temporal)

    if op == "and":
        return _and(g(x) for x in args)
    if op == "or":
        return _or(g(x) for x in args)
    if op == "not":
        _arity(e, 1)
        return _not(g(args[0]))
    if op == "imply":
        _arity(e, 2)
        return _or([_not(g(args[0])), g(args[1])])
    if op in ("exists", "forall"):
        _arity(e, 2)
        if not isinstance(args[0], list):
            raise PDDLError(f"{op} needs a variable list: {to_text(e)}")
        vs = parse_vars(args[0])
        parts = []
        for combo in product(*(U.domain_of(t) for _, t in vs)):
            parts.append(g(args[1], {**b, **{v: o for (v, _), o in zip(vs, combo)}}))
            # short-circuit
            if op == "exists" and parts[-1] is True:
                return True
            if op == "forall" and parts[-1] is False:
                return False
        return _or(parts) if op == "exists" else _and(parts)
    if op == "=":
        _arity(e, 2)
        x, y = (_term(t, U, b) for t in args)
        return x == y

    if op in TEMPORAL_OPS and not (op == "at" and len(args) == 2 and args[0] != "end"):
        if not temporal:
            raise PDDLError(f"'{op}' is a trajectory operator; put it in :constraints, not the goal")
        if op == "at":                                  # (at end f)
            return ("END", ground(args[1], U, b, False))
        sub = lambda x: ground(x, U, b, temporal)
        if op in ("always",):
            _arity(e, 1)
            return ("G", sub(args[0]))
        if op in ("sometime", "eventually"):
            _arity(e, 1)
            return ("F", sub(args[0]))
        if op == "next":
            _arity(e, 1)
            return ("X", sub(args[0]))
        if op == "until":
            _arity(e, 2)
            return ("U", sub(args[0]), sub(args[1]))
        if op == "at-most-once":
            _arity(e, 1)
            return ("AMO", ground(args[0], U, b, False), 0)
        if op == "sometime-before":       # if f ever holds, g held at an earlier state
            _arity(e, 2)
            return ("SB", ground(args[0], U, b, False), ground(args[1], U, b, False))
        if op == "sometime-after":        # whenever f holds, g holds then or later
            _arity(e, 2)
            f, h = ground(args[0], U, b, False), ground(args[1], U, b, False)
            return ("G", _or([_not(f), ("F", h)]))

    # predicate
    if op not in U.predicates:
        raise PDDLError(f"unknown predicate '{op}' (known: {', '.join(sorted(U.predicates))})")
    if len(args) != U.predicates[op]:
        raise PDDLError(f"'{op}' takes {U.predicates[op]} arguments: {to_text(e)}")
    terms = tuple(_term(t, U, b) for t in args)
    if op in DYNAMIC:
        return ("atom", (op, *terms))
    return (op, *terms) in U.static


def _arity(e, n):
    if len(e) - 1 != n:
        raise PDDLError(f"'{e[0]}' takes {n} argument(s): {to_text(e)}")


def _term(t, U, b):
    if isinstance(t, list):
        raise PDDLError(f"expected an object or variable, got {to_text(t)}")
    if t.startswith("?"):
        if t not in b:
            raise PDDLError(f"unbound variable {t}")
        return b[t]
    if t not in U.all_objects:
        raise PDDLError(f"unknown object '{t}'")
    return t


# ================================================================ evaluation

def holds(f, state) -> bool:
    """state: object with .atom(key) -> bool. f must be a state (non-temporal) formula."""
    if f is True or f is False:
        return f
    k = f[0]
    if k == "atom":
        return state.atom(f[1])
    if k == "not":
        return not holds(f[1], state)
    if k == "and":
        return all(holds(x, state) for x in f[1])
    if k == "or":
        return any(holds(x, state) for x in f[1])
    raise PDDLError(f"temporal operator {k} inside a state formula")


def holds3(f, atom3):
    """Kleene 3-valued evaluation: atom3(key) -> True / False / None (unknown)."""
    if f is True or f is False:
        return f
    k = f[0]
    if k == "atom":
        return atom3(f[1])
    if k == "not":
        v = holds3(f[1], atom3)
        return None if v is None else not v
    if k in ("and", "or"):
        unknown = False
        for x in f[1]:
            v = holds3(x, atom3)
            if v is (k == "or"):
                return v
            unknown |= v is None
        return None if unknown else (k == "and")
    raise PDDLError(f"temporal operator {k} inside a state formula")


# ================================================================ LTL progression

def is_temporal(f) -> bool:
    return isinstance(f, tuple) and f[0] in ("G", "F", "X", "U", "AMO", "SB", "END") or (
        isinstance(f, tuple) and f[0] in ("and", "or", "not") and
        any(is_temporal(x) for x in (f[1] if f[0] != "not" else (f[1],))))


def progress(f, state):
    """Formula left to satisfy on the rest of the trace after seeing `state`."""
    if f is True or f is False:
        return f
    k = f[0]
    if not is_temporal(f):
        return holds(f, state)
    if k == "and":
        return _and(progress(x, state) for x in f[1])
    if k == "or":
        return _or(progress(x, state) for x in f[1])
    if k == "not":
        raise PDDLError("negation of a temporal operator is not supported; push it inside")
    if k == "G":
        return _and([progress(f[1], state), f])
    if k == "F":
        return _or([progress(f[1], state), f])
    if k == "X":
        return f[1]
    if k == "U":
        return _or([progress(f[2], state), _and([progress(f[1], state), f])])
    if k == "END":
        return f
    if k == "AMO":
        now, phase = holds(f[1], state), f[2]
        if phase == 0:
            return ("AMO", f[1], 1) if now else f
        if phase == 1:
            return f if now else ("AMO", f[1], 2)
        return False if now else f
    if k == "SB":
        if holds(f[1], state):
            return False
        return True if holds(f[2], state) else f
    raise PDDLError(f"unknown temporal operator {k}")


def accepts_at_end(f, state) -> bool:
    """Does the remaining formula accept if the trace stops here (after progressing `state`)?"""
    if f is True or f is False:
        return f
    k = f[0]
    if k == "and":
        return all(accepts_at_end(x, state) for x in f[1])
    if k == "or":
        return any(accepts_at_end(x, state) for x in f[1])
    if k in ("G", "AMO", "SB"):
        return True
    if k in ("F", "U", "X"):
        return False
    if k == "END":
        return holds(f[1], state)
    return False      # a state formula left over from (next f): there is no next state
