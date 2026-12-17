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


def test_rest_client_with_local_server():
    """GeminiREST (used where google-genai can't be installed, e.g. Python 3.8) against a fake
    server: checks the request it sends, a 429 retry, and that the answer is parsed."""
    import json
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import gemini_client
    got, answers = [], [None, {"blocks": [{"row": "top", "col": 0, "letter": "C", "color": "blue"}]}]

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.headers.get("x-goog-api-key"),
                        json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            ans = answers[len(got) - 1]
            if ans is None:
                body, code = b'{"error": {"message": "Please retry in 0.01s"}}', 429
            else:
                body, code = json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps(ans)}]}}]}).encode(), 200
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    old = os.environ.get("GEMINI_API_KEY")
    os.environ["GEMINI_API_KEY"] = "test-key"
    try:
        c = gemini_client.GeminiREST("m", rate_limit_retries=2)
        c.url = f"http://127.0.0.1:{srv.server_address[1]}/"
        out = c.generate_json("sys", [b"jpegbytes"], "read", perception.TableReading)
    finally:
        srv.shutdown()
        if old is None:
            del os.environ["GEMINI_API_KEY"]
        else:
            os.environ["GEMINI_API_KEY"] = old
    assert out == answers[1] and len(got) == 2 and got[0][0] == "test-key"
    body = got[1][1]
    schema = body["generationConfig"]["responseSchema"]
    assert schema["properties"]["blocks"]["items"]["properties"]["letter"] == {"type": "STRING"}
    assert body["contents"][0]["parts"][0]["inlineData"]["mimeType"] == "image/jpeg"
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for n, f in tests:
        f()
        print(f"ok  {n}")
    print(f"{len(tests)} passed")
