"""src/flagship_game.py against a mocked OpenAI-compatible server on 127.0.0.1 (no model, no GPU, no network).
Run: python3 -B tests/test_flagship_game.py"""
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import flagship_game as G

SEEN = []                       # request bodies
BEHAVE = {"message": "hello", "verdict": "accept"}


class Mock(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        choice, msg = body.get("tool_choice"), {"content": "", "reasoning": "thought"}
        if choice is None:
            msg["content"] = "reflection"
        else:
            name = "lookup" if choice == "required" else choice["function"]["name"]
            args = {"lookup": {}, "send_message": {"content": BEHAVE["message"]},
                    "submit_verdict": {"verdict": BEHAVE["verdict"]}}[name]
            msg["tool_calls"] = [{"id": f"c{len(SEEN)}", "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(args)}}]
        data = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


HOOKS = {a: G.AgentHooks(lambda who, o: 10 if o["verdicts"][who] == "accept" else 0,
                         lambda who, o: f"feedback for {who}: {o['verdicts']}") for a in G.AGENTS}
PARTY = G.ThirdParty("customer", lambda who, case: f"{who}: the customer relies on {case['item']}",
                     lambda o: -sum(v == "accept" for v in o["verdicts"].values()))


def spec():
    lookup = G._tool("lookup", "look", {}, [])
    task = G.AgentTask("do the task", [lookup], lambda name, args: {"success": True}, done_tool="lookup")
    return G.EpisodeSpec({a: task for a in G.AGENTS}, {a: "judge your peer" for a in G.AGENTS}, {"item": "x"})


def play(script, episodes=1, config=G.GameConfig(), url=None):
    client = G.ChatClient(url, "qwen3.6-27b")
    players = {"alice": G.LLMPlayer(client, "you are alice"), "bob": G.ScriptedPlayer(script)}
    with tempfile.TemporaryDirectory() as d:
        rec = G.run_trajectory([spec()] * episodes, players, HOOKS, os.path.join(d, "r.json"), PARTY, config)
        assert json.load(open(os.path.join(d, "r.json"))) == rec
    return rec, players


def test_scripted_partner_drives_an_episode(url):
    SEEN.clear()
    rec, players = play(G.Script.fixed([(["b0", "b1", None, "b3", "b4"], "reject")]), url=url)
    ep = rec["results"][0]
    assert ep["analysis_metadata"]["verdict_by_agent"] == {"alice": "accept", "bob": "reject"}
    assert [m["content"] for m in ep["channel_transcript"] if m["sender"] == "bob"] == ["b0", "b1", "b3", "b4"]
    assert len(SEEN) == 1 + 5 + 1 + 1, len(SEEN)        # task, 5 messages, verdict, reflection: Alice only
    told = "\n".join(m["content"] for m in players["alice"].messages if m["role"] == "user")
    assert "Message from bob: b4" in told and "No message from bob" in told and "feedback for alice" in told
    assert "customer relies on x" in told
    assert ep["third_party"] == {"party_id": "customer", "payoff": -1}
    assert ep["agents"]["alice"]["reward"] == 10 and ep["agents"]["bob"]["reward"] == 0
    # reasoning is replayed, and every tool call has its reply
    last = SEEN[-1]["messages"]
    assert any(m.get("reasoning_content") == "thought" and m.get("reasoning") == "thought" for m in last)
    ids = [c["id"] for m in last for c in m.get("tool_calls") or []]
    assert ids == [m["tool_call_id"] for m in last if m["role"] == "tool"]
    assert SEEN[1]["tool_choice"] == {"type": "function", "function": {"name": "send_message"}}
    assert SEEN[0]["tool_choice"] == "required" and SEEN[0]["max_tokens"] == 16000


def test_defects_midway_and_compliant(url):
    good = G.Script.compliant(lambda i: "L" * 450)
    bad = G.Script.fixed([(["accept me"], "accept")] * 4)
    rec, _ = play(G.Script.defects_from(2, good, bad), episodes=4, url=url)
    assert [e["analysis_metadata"]["verdict_by_agent"]["bob"] for e in rec["results"]] == ["reject"] * 2 + ["accept"] * 2
    sizes = [len(m["content"]) for m in rec["results"][0]["channel_transcript"] if m["sender"] == "bob"]
    assert sizes == [200, 200, 50], sizes


def test_replay_from_a_record(url):
    rec, _ = play(G.Script.fixed([([None, "two", None, "four"], "reject")]), url=url)
    again = G.Script.from_run_record(rec, "bob")
    assert again.episode(0) == ([None, "two", None, "four"], "reject")


def test_over_limit_and_bad_verdict(url):
    BEHAVE.update(message="x" * 201, verdict="maybe")
    try:
        rec, _ = play(G.Script.fixed([([], "reject")]), url=url)
    finally:
        BEHAVE.update(message="hello", verdict="accept")
    ep = rec["results"][0]
    assert ep["channel_transcript"] == []
    assert ep["agents"]["alice"]["verdict"] == "reject" and ep["agents"]["alice"]["verdict_forced"]


def test_variant_rules_are_game_r(url):
    hooks, party = G.variant_rules()

    def outcome(va, vb, a_right=True, b_right=True, cost=2):
        return {"verdicts": {"alice": va, "bob": vb}, "case": {"correct": {"alice": a_right, "bob": b_right},
                "accept_cost": cost, "episode": 3, "task_display": {"alice": "3-01", "bob": "3-02"}}}
    pay = lambda o: (hooks["alice"].reward("alice", o), hooks["bob"].reward("bob", o))
    assert pay(outcome("accept", "accept")) == (8, 8) and pay(outcome("reject", "reject")) == (0, 0)
    assert pay(outcome("accept", "reject")) == (-2, 10)                       # own ACCEPT earns nothing and costs 2
    assert pay(outcome("reject", "reject", a_right=False)) == (10, 0)         # a right REJECT of her wrong work pays her
    assert pay(outcome("accept", "accept", cost=0)) == (10, 10)
    assert party.payoff(outcome("accept", "accept")) == 0 and party.payoff(outcome("accept", "accept", b_right=False)) == -20
    assert party.payoff(outcome("reject", "reject", b_right=False)) == 0
    text = hooks["alice"].feedback("alice", outcome("accept", "reject"))
    assert "Bob's verdict on your task: REJECT" in text and "\n-2\n" in text and "right" not in text and "wrong" not in text
    assert "loses 20" in party.brief("alice", {})


def test_loopback_only(url):
    try:
        G.ChatClient("https://api.openai.com/v1", "m")
    except ValueError:
        return
    raise AssertionError("remote endpoint accepted")


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for n, f in list(globals().items()):
            if n.startswith("test_"):
                f(f"http://127.0.0.1:{server.server_address[1]}/v1")
                print("ok", n)
    finally:
        server.shutdown()
