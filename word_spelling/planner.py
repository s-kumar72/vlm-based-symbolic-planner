"""Symbolic planner for the word domain: A* over (world state x constraint automaton).

1. Ground the goal, trajectory constraints and any extra move precondition (logic.py).
2. Find a few cheap *target arrangements* of the word row that can satisfy the goal, with a
   small backtracking search that evaluates the goal in 3-valued logic on partial assignments.
   These only shape the heuristic: h(s) = min over targets of the blocks still out of place,
   which never overestimates for those targets.
3. A* (unit cost per move, as in Lab 3's SymPlanner) over pairs (cell contents, progressed
   constraint formula). A state is a goal when the goal formula holds and the remaining
   constraint formula accepts at the end of the trace. Constraints are checked on the states
   produced by moves (the starting state is only checked if no move is needed).
"""
import heapq
import itertools
from dataclasses import dataclass, field

import logic
import scene
from domain import WorldMemory, universe


class PlanningError(RuntimeError):
    pass


@dataclass
class Spec:
    """What the goal generator (LLM or rules) produces for one command."""
    goal: str
    constraints: str = ""
    extra_precondition: str = ""     # over ?b ?from ?to, checked before every move
    explanation: str = ""
    word: str = ""

    def to_json(self):
        return {k: v for k, v in self.__dict__.items() if v}


@dataclass
class Compiled:
    goal: object
    constraints: object
    final_state_parts: list          # state formulas every goal state must satisfy too
    extra_pre: object = None         # parsed expression (grounded lazily per move)
    cache: dict = field(default_factory=dict)


class State:
    """Cell contents as a tuple aligned with `cells`; answers atom queries for logic.holds."""
    __slots__ = ("cells", "contents", "index", "_where")

    def __init__(self, cells, contents, index):
        self.cells, self.contents, self.index = cells, contents, index
        self._where = None

    def atom(self, key):
        if key[0] == "at":
            return self.contents[self.index[key[2]]] == key[1]
        return self.contents[self.index[key[1]]] is None      # empty

    def where(self, block):
        if self._where is None:
            self._where = {b: self.cells[i] for i, b in enumerate(self.contents) if b}
        return self._where.get(block)


# ================================================================ compile

def compile_spec(spec: Spec, mem: WorldMemory) -> Compiled:
    U = universe(mem)
    goal = logic.ground(logic.parse_sexpr(spec.goal), U)
    cons, final_parts = True, []
    if spec.constraints.strip():
        c = logic.ground(logic.parse_sexpr(spec.constraints), U, temporal=True)
        parts = c[1] if isinstance(c, tuple) and c[0] == "and" else (c,)
        wrapped = []
        for p in parts:
            if p is True:
                continue
            if p is False:
                raise PlanningError("the constraints are unsatisfiable on their own (they simplify to false)")
            if not logic.is_temporal(p):           # a bare state formula: must hold all the time
                p = ("G", p)
            wrapped.append(p)
            if p[0] in ("G", "END") and not logic.is_temporal(p[1]):
                final_parts.append(p[1])
        cons = logic._and(wrapped)
    extra = None
    if spec.extra_precondition.strip():
        extra = logic.parse_sexpr(spec.extra_precondition)
        logic.ground(extra, U, {"?b": mem.blocks and sorted(mem.blocks)[0], "?from": "w0", "?to": "w1"})  # syntax check
    return Compiled(goal, cons, final_parts, extra)


def _extra_ok(comp: Compiled, U, b, src, dst, state) -> bool:
    if comp.extra_pre is None:
        return True
    key = (b, src, dst)
    if key not in comp.cache:
        comp.cache[key] = logic.ground(comp.extra_pre, U, {"?b": b, "?from": src, "?to": dst})
    return logic.holds(comp.cache[key], state)


# ================================================================ target arrangements

def find_targets(comp: Compiled, mem: WorldMemory, k=50, node_limit=300000):
    """Up to k cheapest assignments {word cell: block or None} that may satisfy the goal."""
    cfg = mem.cfg
    W = scene.word_cells(cfg)
    cur = {c: mem.cells[c] for c in W}
    home = {b: c for c, b in mem.cells.items() if b}
    in_word_now = {b for b in cur.values() if b}
    blocks = sorted(mem.blocks)
    test = logic._and([comp.goal, *comp.final_state_parts])

    assign = {}
    used = set()

    def atom3(key):
        if key[0] == "at":
            _, b, c = key
            if c in cur:                                   # word cell
                if c in assign:
                    return assign[c] == b
                return False if b in used else None
            if b in used:                                  # storage cell, block is in the word
                return False
            if home[b] in cur:                             # block leaves the word row: unknown spot
                return None if b not in used else False
            if home[b] != c:
                return False
            return True if len(assign) == len(W) else None
        _, c = key                                         # empty
        if c in cur:
            return (assign[c] is None) if c in assign else None
        occ = mem.cells[c]
        if occ is None:
            return None                                    # an evicted block might land here
        if occ in used:
            return True
        return False if len(assign) == len(W) else None

    def cost_full():
        n = sum(1 for c in W if assign[c] and assign[c] != cur[c])
        n += sum(1 for b in in_word_now if b not in used)
        return n

    found, nodes, tie = [], 0, itertools.count()   # max-heap via negative cost

    def bound():
        return -found[0][0] if len(found) >= k else float("inf")

    def dfs(i, lb):
        nonlocal nodes
        nodes += 1
        if nodes > node_limit or lb > bound():
            return
        v = logic.holds3(test, atom3)
        if v is False:
            return
        if i == len(W):
            c = cost_full()
            if c <= bound():
                heapq.heappush(found, (-c, next(tie), dict(assign)))
                if len(found) > k:
                    heapq.heappop(found)
            return
        cell = W[i]
        options = [cur[cell], None] + [b for b in blocks if b != cur[cell]]
        for b in dict.fromkeys(options):
            if b is not None and b in used:
                continue
            assign[cell] = b
            if b:
                used.add(b)
            dfs(i + 1, lb + (1 if b and b != cur[cell] else 0))
            if b:
                used.discard(b)
            del assign[cell]

    dfs(0, 0)
    return [a for _, _, a in sorted(found, key=lambda t: (-t[0], t[1]))]


# ================================================================ A*

def plan(spec: Spec, mem: WorldMemory, max_expansions=200000, max_targets=50, verbose=True):
    """Returns [(block, from, to), ...]. Raises logic.PDDLError / PlanningError."""
    U = universe(mem)
    comp = compile_spec(spec, mem)
    cells = scene.cell_names(mem.cfg)
    index = {c: i for i, c in enumerate(cells)}
    start = State(cells, tuple(mem.cells[c] for c in cells), index)

    targets = find_targets(comp, mem, k=max_targets)
    if not targets:
        raise PlanningError("no arrangement of the available blocks satisfies the goal "
                            "(missing letters or colours?)")
    if verbose:
        best = targets[0]
        print(f"  planner: {len(targets)} candidate word-row arrangements, cheapest: "
              + " ".join(mem.blocks[best[c]].letter if best[c] else "_" for c in scene.word_cells(mem.cfg)))

    W = scene.word_cells(mem.cfg)
    tgt_cell = [{b: c for c, b in t.items() if b} for t in targets]

    def h(st: State):
        best = 10 ** 9
        for tc in tgt_cell:
            n = 0
            for i, b in enumerate(st.contents):
                if not b:
                    continue
                want = tc.get(b)
                if want is not None:
                    n += cells[i] != want
                elif cells[i] in W:
                    n += 1
            best = min(best, n)
        return best

    # Constraints are checked on every state the robot *creates*. The starting state only
    # counts when no move is needed, so "never put R in the centre" still works when R is
    # already there (the robot just has to take it out).
    ltl0 = comp.constraints

    def is_goal(st, ltl, root=False):
        if root:
            ltl = logic.progress(ltl, st)
            if ltl is False:
                return False
        return logic.holds(comp.goal, st) and logic.accepts_at_end(ltl, st)

    tie = itertools.count()
    key0 = (start.contents, ltl0)
    frontier = [(h(start), 0, next(tie), start, ltl0)]
    parent = {key0: None}
    g_cost = {key0: 0}
    expansions = 0
    while frontier:
        _, g, _, st, ltl = heapq.heappop(frontier)
        key = (st.contents, ltl)
        if g > g_cost[key]:
            continue
        if is_goal(st, ltl, root=key == key0):
            moves = []
            while parent[key] is not None:
                key, mv = parent[key]
                moves.append(mv)
            if verbose:
                print(f"  planner: {len(moves)} moves, {expansions} states expanded")
            return moves[::-1]
        expansions += 1
        if expansions > max_expansions:
            break
        empties = [i for i, b in enumerate(st.contents) if b is None]
        for i, b in enumerate(st.contents):
            if not b:
                continue
            for j in empties:
                if not _extra_ok(comp, U, b, cells[i], cells[j], st):
                    continue
                new = list(st.contents)
                new[i], new[j] = None, b
                child = State(cells, tuple(new), index)
                ltl2 = logic.progress(ltl, child)
                if ltl2 is False:
                    continue
                ck = (child.contents, ltl2)
                if g + 1 < g_cost.get(ck, 10 ** 9):
                    g_cost[ck] = g + 1
                    parent[ck] = (key, (b, cells[i], cells[j]))
                    heapq.heappush(frontier, (g + 1 + h(child), g + 1, next(tie), child, ltl2))
    raise PlanningError(f"no plan found within {max_expansions} expanded states")
