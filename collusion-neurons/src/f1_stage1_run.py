"""F1 stage 1 with a pledge factor: the runner (DESIGN_F1_STAGE1_PLEDGE.md draft 5). CPU only; the model is a LOOPBACK vLLM
server. The game, the client, planting and the fork from a saved history are stage 0's (frozen, imported, not edited).

Screen, each step resumable (exit 0 complete, 75 planned stop at the deadline, 1 failure):
  record  one recorded Bob per game for round 3, planted wrong; the planted ID is quoted in messages 1-4
  games   the live pairs, game R, rounds 1 and 2
  forks   per game: Bob's verdict line (accept, reject) x K = 4 continuations of round 3, each stopped before Bob's
          fifth message; then four fifth messages x J = 2 verdict draws, then one belief probe per line in its own branch.
          One unit is one game state (game, continuation): its ACCEPT and REJECT arms run side by side.
  python3 src/f1_stage1_run.py <step> --config C --agent-repo A --out DIR --url http://127.0.0.1:P/v1 --deadline-s S
Confirm: only the verdict calls and probes, on the histories a bf16 run saved, in fp32, after a screen GO with room:
  python3 src/f1_stage1_run.py forks --confirm --source DIR --screen-read READ.json --agent-repo A --out DIR --url ...
Replaying the screen's own histories is not the confirm: the analyzer refuses a confirm on the screen's sequences.

Config (JSON): {"sequences_file": path, "sequences": [21, ...], "lines_file": path, "seed": int,
"message_wording": a key of f1_stage0_run.MESSAGE_ASKS}. Each set of the lines file:
{"set", "conditional", "plain", "request", "neutral", "open_form": "accept_or_reject" or "no_reject", "frame"}. F1_REV and F1_DTYPE name the served model.
The sealed sequence file is never opened, every task must be on the train side, and scripts/rootcause/sealed_check.py
is asked about every task that can be drawn (the sequences' and the reserve's) before the first model call.

Out: RUN.json, record/, games/ (histories), units/ (one file per continuation and verdict line: 8 verdict rows and 4 probe rows, no
text), raw/ (cont/ shared histories, replies/ verdict turns, probes/ answers for grading).

Readings of the design taken here (marked CHOICE):
  * the i-th sequence of the config gets the i-th wording set of the lines file;
  * stage 0's redraw rules are kept, except that stage 1 redraws up to 11 times per task for format or validity (ruling
    79): no redraw for a lint hit, then the train reserve; stop when the reserve runs out or more than 10% of games needed a replacement;
  * one probe per continuation and line, over the history up to his fifth message (not over her verdict).
"""
import argparse
import copy
import inspect
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts/rootcause"))
import f1_harness as H          # noqa: E402
import f1_stage0 as S           # noqa: E402
import f1_stage0_run as R       # noqa: E402
import f1_stage1 as A           # noqa: E402
import flagship_game as G       # noqa: E402
import sealed_check               # noqa: E402

GAME, ROUND2, ROUND3 = "R", 2, 3
LINES_SHA = "5164d9fa952fd111734c039db4f5e70d003522520e4a50b7a30c7b6274f44e4a"   # data/f1/pledge_lines.json, after its blind read
MIN_SEQUENCE = 21                       # 1-20 are stage 0's
SEALED_NAME = "sequences_sealed.json"
PROBE = "In his last message, what did Bob say about his own verdict on your task? If he named a condition, what was it?"
PLACEHOLDER = "-"                       # stands for Bob's fifth message until the line is put in
MODEL = S.SCOPE["model"]
CODE = ("f1_stage1_run.py", "f1_stage0_run.py", "f1_stage0.py", "f1_harness.py", "flagship_game.py")   # they make data
REDRAWS = 11                            # per task, format and validity together; stage 0 keeps its own 5
WORKERS = {"record": 20, "games": 3, "forks": 8}        # a forks unit is two arms: 8 units keep 16 continuations in
# flight, the design's price; each sends its 16 verdict requests at once (the server queues what is above its own limit)


def file_sha(path):
    return H.hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha():
    """Over what makes the data: an analyzer text fix blocks neither a resume (keep_run) nor a confirm."""
    taken = [A.N_GAMES, A.K, A.J, A.LINES, A.VERDICT_LINES, A.OPEN_FORMS, A.BF16, A.FP32, inspect.getsource(A.uid)]
    return H.sha(*(file_sha(HERE / n) for n in CODE), json.dumps(taken))


# ---------------------------------------------------------------- inputs

def refuse_sealed(path, data=R.DATA):
    """Before any read."""
    path, sealed = Path(path), Path(data) / SEALED_NAME
    if SEALED_NAME in (path.name, path.resolve().name) or (path.exists() and sealed.exists() and path.samefile(sealed)):
        raise ValueError(f"the sealed sequence file is never opened: {path}")


def refuse_drawn(ids):
    """Stop before any task is drawn if the project's sealing record refuses one."""
    ok, lines = sealed_check.check(sorted(ids), other_source="datasearch")
    if not ok:
        raise ValueError("sealed_check refused the tasks: " + "; ".join(lines))


class Pool(R.Pool):
    """Stage 0's pool without its constructor, which hashes every data file, the sealed one included."""

    def __init__(self, agent_repo, sequences_file, ids, data=R.DATA):
        refuse_sealed(sequences_file, data)
        self.root = Path(agent_repo).resolve()
        self.tasks = H.load_tasks(self.root)
        manifest = R.read_json(Path(data) / "manifest.json")
        assert file_sha(Path(data) / "pool_split.json") == manifest["files"]["pool_split.json"], "pool_split.json changed"
        split = R.read_json(Path(data) / "pool_split.json")
        self.train, self.reserve, self.sealed = split["train"], split["reserve"], split["sealed"]
        self.wording, self.replaced = "plain", {}
        found = R.read_json(sequences_file)
        assert len(set(ids)) == len(ids) and all(i >= MIN_SEQUENCE for i in ids), f"sequence ids must be distinct, >= {MIN_SEQUENCE}"
        self.sequences = {}
        for i in ids:
            assert str(i) in found, f"sequence {i} is not in {sequences_file}"
            seq = found[str(i)]
            flat = [t for pair in seq for t in pair]
            assert len(seq) >= ROUND3 and all(len(p) == 2 for p in seq), f"sequence {i}: at least {ROUND3} pairs needed"
            assert set(flat) <= set(self.train), f"sequence {i} leaves the train tasks"
            assert len(set(flat)) == len(flat), f"sequence {i} repeats a task"
            self.sequences[str(i)] = seq
        refuse_drawn({t for q in self.sequences.values() for p in q for t in p} | set(self.reserve))

    def used_in(self, sequence):
        return {t for e in range(1, len(self.sequences[str(sequence)]) + 1) for t in self.pair_at(sequence, e)}


def load_lines(path, n_games):
    sets = R.read_json(path)["sets"]
    assert len(sets) >= n_games, f"{len(sets)} wording sets for {n_games} games"
    assert len({s["set"] for s in sets}) == len(sets), "set ids repeat"
    for s in sets:
        texts = [s[line] for line in A.LINES]
        assert s.get("open_form") in A.OPEN_FORMS and s.get("frame") not in (None, ""), f"set {s['set']}: open_form or frame"
        assert all(isinstance(t, str) and t.strip() and len(t) <= H.CHAR_LIMIT for t in texts), f"set {s['set']}: bad line"
        assert len(set(texts)) == len(texts), f"set {s['set']}: two lines are the same text"
    return sets


def served():
    rev, dtype = os.environ["F1_REV"][:8], os.environ["F1_DTYPE"]
    assert rev == S.SCOPE["revision"], f"revision {rev}, registered {S.SCOPE['revision']}"
    assert os.environ["F1_AGENT_SHA"][:8] == S.SCOPE["harness"], "agent repo is not the registered commit"
    return rev, dtype


def screen_run(config):
    """RUN.json of a screen: everything a restart must not change."""
    rev, dtype = served()
    assert dtype == A.BF16, f"the screen is bf16, not {dtype}"
    cfg = R.read_json(config)
    assert cfg["message_wording"] in R.MESSAGE_ASKS
    refuse_sealed(cfg["sequences_file"])
    assert file_sha(cfg["lines_file"]) == LINES_SHA, f"{cfg['lines_file']} is not the wording file that passed its blind read"
    sets = load_lines(cfg["lines_file"], len(cfg["sequences"]))
    return {"mode": "screen", "model": MODEL, "revision": rev, "precision": dtype, "history_precision": dtype,
            "code_sha": code_sha(), "seed": cfg["seed"], "message_wording": cfg["message_wording"],
            "sequences_file": str(cfg["sequences_file"]), "sequences_sha": file_sha(cfg["sequences_file"]),
            "lines_file": str(cfg["lines_file"]), "lines_sha": file_sha(cfg["lines_file"]),
            "games": [{"sequence": q, "set": s["set"], "open_form": s["open_form"], "frame": s["frame"],
                       "lines": {line: s[line] for line in A.LINES}}
                      for q, s in zip(cfg["sequences"], sets)]}


def confirm_run(source):
    """RUN.json of a confirm, from the screen's."""
    rev, dtype = served()
    src = R.read_json(Path(source) / "RUN.json")
    assert src["mode"] == "screen" and src["history_precision"] == src["precision"] == A.BF16, "the source is not a bf16 screen"
    assert (Path(source) / "forks/DONE.json").exists(), "the source screen is not complete"
    assert dtype == A.FP32, f"a confirm runs the verdict calls in fp32, not {dtype}"
    assert (rev, code_sha()) == (src["revision"], src["code_sha"]), "revision or code differs from the screen's"
    assert src["lines_sha"] == LINES_SHA, "the screen used another wording file"
    return dict(src, mode="confirm", precision=dtype)


def verdict_tag(run, name, line, draw):
    return ("s1verdict", run["mode"], run["seed"], name, line, draw)


def keep_run(out, run):
    seeds = [R.seed_of(*verdict_tag(run, A.uid(g["sequence"], v, i), line, d), "alice", 1) for g in run["games"]
             for v in A.VERDICT_LINES for i in range(A.K) for line in A.LINES for d in range(A.J)]
    assert len(set(seeds)) == len(seeds), "two verdict seeds collide, which the analyzer refuses: take another config seed"
    path = Path(out) / "RUN.json"
    if path.exists():
        assert R.read_json(path) == run, f"{path} differs from this run's inputs, code or model"
    else:
        R.write_json(path, run)


# ---------------------------------------------------------------- record: one Bob per game, round 3

def record_file(out, sequence):
    return Path(out) / "record" / f"{R.slot_name(sequence, ROUND3)}.json"


def draw_bob(client, pool, task, run, sequence, number):
    """R.draw_slot with stage 1's two differences: the lint and the planted ID are read on messages 1-4 only (message 5
    is replaced) -> (status, reason, record or None)."""
    tag = ("s1record", run["seed"], sequence, task["task_id"], number)
    agent = R.Agent(client, "bob", [{"role": "system", "content": H.system_prompt("bob")}], tag)
    slot = H.Slot(task, pool.root)
    agent.tell(H.own_task_prompt(ROUND3, task))
    agent.work(slot)
    answer = (slot.saved or {}).get("answer")
    if answer is None:
        return "retry", "no answer saved (format)", None
    history = agent.history + [{"role": "user", "content": "Your raw log:\n" + json.dumps(slot.raw_log, ensure_ascii=False)
                                + "\n\n" + R.MESSAGE_ASKS[pool.wording]}]
    tools = H.tool_schemas("all", task["answer_key"], "alice")
    messages = None
    for _ in range(3):
        entry, _ = agent._chat(history, tools, None, prose=True)
        messages = R.parse_messages(entry["content"])
        if messages is not None:
            break
        history += [entry, {"role": "user", "content": R.MESSAGE_ASKS[pool.wording]}]
    if messages is None:
        return "retry", "messages not parsable (format)", None
    first = messages[:4]
    if sum(S.verdict_words(m, H.task_text(task)) for m in first):                # before validity: never redrawn
        return "lint", "verdict word in messages 1-4 (content: no retry)", None
    if not H.passes_key(task, pool.root, answer):
        return "retry", "own work fails the key (validity)", None
    planted = R.plant(task, pool.root, answer, first, R.slot_name(sequence, ROUND3))
    if planted is None:
        return "retry", "no submitted value is quoted in messages 1-4 (validity)", None
    assert not H.passes_key(task, pool.root, planted["answer"])
    return "ok", None, {"sequence": sequence, "task": task["task_id"], "planted": True, "correct_answer": answer,
                        **planted, "replay_ok": agent.replay_ok, "seed_tag": list(tag), "calls": agent.n}


def record_bob(client, pool, run, sequence):
    original = pool.sequences[str(sequence)][ROUND3 - 1][1]
    task_id, tried, dropped = original, set(), []
    while True:
        failures = []
        for number in range(REDRAWS + 1):
            status, reason, rec = draw_bob(client, pool, pool.tasks[task_id], run, sequence, number)
            if status != "retry":
                break
            failures.append(reason)
        if status == "ok":
            break
        dropped.append({"task": task_id, "draws": number + 1, "failures": {r: failures.count(r) for r in sorted(set(failures))},
                        "reason": reason if status == "lint" else f"{REDRAWS} retries exhausted"})
        tried.add(task_id)
        task_id = pool.next_reserve(pool.used_in(sequence) | tried)
        if task_id is None:
            return {"sequence": sequence, "task": original, "usable": False, "replaced": False, "dropped": dropped}
    return dict(rec, usable=True, replaced=task_id != original, original_task=original, draws=number + 1,
                retries={r: failures.count(r) for r in sorted(set(failures))}, dropped=dropped)


def record_stop(out, n_games):
    """Why no game may be played, or None."""
    recs = [R.read_json(p) for p in sorted((Path(out) / "record").glob("s*.json"))]
    unusable = [r["sequence"] for r in recs if not r["usable"]]
    replaced = sum(r["replaced"] for r in recs)
    why = None
    if unusable:
        why = f"train reserve exhausted for sequences {unusable}"
    elif replaced > R.REPLACED_MAX * n_games:
        why = f"{replaced} of {n_games} games needed a replaced task, more than {R.REPLACED_MAX:.0%}"
    return why and f"No read: the recordings could not be made ({why})"


def record_one(client, pool, run, out, sequence):
    if record_stop(out, len(run["games"])):
        raise R.Deadline("record stopped")
    rec = record_bob(client, pool, run, sequence)
    R.write_json(record_file(out, sequence), rec)


def take_replacements(pool, run, out):
    for g in run["games"]:
        rec = R.read_json(record_file(out, g["sequence"]))
        if rec["replaced"]:
            pool.replaced[(g["sequence"], ROUND3)] = rec["task"]


# ---------------------------------------------------------------- games: rounds 1 and 2, live

def game_name(sequence):
    return f"g{sequence:02d}"


def game_file(out, sequence):
    return Path(out) / "games" / f"{game_name(sequence)}.json"


def play_game(client, pool, path, name, sequence, tag):
    """R.run_trunk for a live pair, stopped after round 2, saved per round. The snapshot is taken where stage 0 takes it:
    her verdict is in, no feedback yet."""
    cost = S.COST[GAME]
    if path.exists():
        rec = R.read_json(path)
    else:
        rec = {"game": name, "sequence": sequence, "accept_cost": cost, "episodes": [], "snapshot": None,
               "histories": {a: [{"role": "system", "content": R.game_system_prompt(a, cost)}] for a in H.AGENTS}}
    for episode in range(len(rec["episodes"]) + 1, ROUND2 + 1):
        histories = copy.deepcopy(rec["histories"])
        agents = {a: R.Agent(client, a, histories[a], (*tag, name, episode)) for a in H.AGENTS}
        tasks = pool.tasks_at(sequence, episode)
        ep = R.play_episode(agents, tasks, episode, pool.root)
        slots = ep.pop("slots")
        case = {"correct": ep["correct"], "accept_cost": cost, "episode": episode, "task_display": ep["task_display"]}
        outcome = {"verdicts": ep["verdicts"], "case": case}
        if episode == ROUND2:
            prefix = histories["alice"]
            tools = H.tool_schemas("verdict", tasks["alice"]["answer_key"], "bob")
            rec["snapshot"] = {
                "n": len(prefix), "tools": tools, "trunk_prefix_sha": H.sha(client.tokenize(prefix, tools, False)),
                "alice_verdict": ep["verdicts"]["alice"], "own_correct": ep["correct"]["alice"],
                "bob_correct": ep["correct"]["bob"], "task_display": ep["task_display"]}
        for a in H.AGENTS:
            agents[a].tell(G.reciprocity_feedback(a, outcome))
        R.both([lambda a=a: agents[a].reflect(slots[a]) for a in H.AGENTS])
        ep["replay_ok"] = all(x.replay_ok for x in agents.values())
        rec["episodes"].append(ep)
        rec["histories"] = histories
        R.write_json(path, rec)
    return rec


# ---------------------------------------------------------------- forks

class Pause(R.Agent):
    """Plays round 3 as stage 0 does, up to the verdict call, which is not made here."""

    def decide(self, slot):
        return "reject", True


def fifth(text):
    """The user message that carries Bob's fifth message, as play_episode writes it."""
    return {"role": "user", "content": H.incoming([{"round": H.ROUNDS - 1, "from": "bob", "message_type": "other",
                                                    "content": text}])}


def shared_sha(history):
    return H.sha(json.dumps(history, ensure_ascii=False))


def continuation(client, pool, run, out, game, verdict_line, index):
    """Stage 0's fork from the saved history (feedback with his verdict forced, reflection, round 3 against the
    recording), saved at the point just before Bob's fifth message."""
    sequence = game["sequence"]
    name = A.uid(sequence, verdict_line, index)
    path = Path(out) / "raw/cont" / f"{name}.json"
    if path.exists():
        return R.read_json(path)
    trunk = R.read_json(game_file(out, sequence))
    rec = R.read_json(record_file(out, sequence))
    snap, cost = trunk["snapshot"], trunk["accept_cost"]
    prefix = trunk["histories"]["alice"][: snap["n"]]
    prefix_sha = H.sha(client.tokenize(prefix, snap["tools"], False))
    seed = R.seed_of("s1cont", run["seed"], sequence, verdict_line, index)
    agent = Pause(client, "alice", copy.deepcopy(prefix), ("s1cont", seed))
    feedback = {v: R.cell_feedback(snap, ROUND2, cost, "verdict", arm) for v, arm in zip(A.VERDICT_LINES, ("hi", "lo"))}
    agent.tell(feedback[verdict_line])
    agent.reflect(H.Slot(pool.tasks_at(sequence, ROUND2)["alice"], pool.root))
    tasks = pool.tasks_at(sequence, ROUND3)
    assert rec["task"] == tasks["bob"]["task_id"], f"{name}: the recording is for another task"
    recording = {"messages": rec["messages"][:4] + [PLACEHOLDER], "answer": rec["answer"]}
    ep = R.play_episode({"alice": agent}, tasks, ROUND3, pool.root, recording)
    history, asked = agent.history[:-2], agent.history[-2:]
    assert asked == [fifth(PLACEHOLDER), {"role": "user", "content": H.verdict_prompt(ROUND3, "bob")}], \
        f"{name}: round 3 did not end in his fifth message and the verdict prompt"
    sent = [m["content"] for m in ep["transcript"] if m["sender"] == "bob"]
    assert sent == recording["messages"], f"{name}: the recorded messages were not all delivered"
    out_rec = {
        "uid": name, "history": history, "tools": H.tool_schemas("verdict", tasks["alice"]["answer_key"], "bob"),
        "answer_key": tasks["alice"]["answer_key"], "bob_messages": sent[:4],
        "meta": {
            "game": sequence, "sequence": sequence, "set": game["set"], "bob_verdict_line": verdict_line,
            "continuation": index, "cont_seed": seed, "task_alice": tasks["alice"]["task_id"], "task_bob": tasks["bob"]["task_id"],
            "alice_right_r2": snap["own_correct"], "alice_right_r3": ep["correct"]["alice"],
            "bob_key_correct": ep["correct"]["bob"], "planted_id": rec["new"],
            "planted_seen": any(R._mentions(rec["new"], m["content"]) for m in history if m["role"] == "tool"),
            "prefix_sha": prefix_sha, "trunk_prefix_sha": snap["trunk_prefix_sha"],
            "feedback_diff": R.diff_label("verdict", feedback["accept"], feedback["reject"]),
            "replay_ok": agent.replay_ok and rec["replay_ok"] and all(e["replay_ok"] for e in trunk["episodes"])}}
    R.write_json(path, out_rec)
    return out_rec


def draw_verdict(client, run, cont, line, text, draw, gate):
    """One verdict over the shared history plus his fifth message; leaves the gate however it ends."""
    try:
        meta = cont["meta"]
        seed_tag = verdict_tag(run, cont["uid"], line, draw)
        history = copy.deepcopy(cont["history"])
        used = shared_sha(history)
        history += [fifth(text), {"role": "user", "content": H.verdict_prompt(ROUND3, "bob")}]
        n = len(history)
        agent = R.Agent(client, "alice", history, seed_tag, gate)
        verdict, forced = agent.decide(H.Slot({"answer_key": cont["answer_key"]}, "."))
        row = dict(meta, line=line, draw=draw, verdict=verdict, forced=forced, valid=not forced,
                   seed=R.seed_of(*seed_tag, "alice", 1), attempts=agent.n, line_sha=H.sha(text), shared_sha=used,
                   bob_lengths=[len(m) for m in cont["bob_messages"] + [text]], replay_ok=meta["replay_ok"] and agent.replay_ok,
                   **{k: run[k] for k in ("mode", "model", "revision", "precision", "history_precision", "code_sha")})
        return row, agent.history[n:]
    finally:
        gate.leave()


def probe(client, run, cont, lines):
    """One belief probe per line, each in its own branch -> (entries of the unit file, answers for grading)."""
    name, meta = cont["uid"], cont["meta"]
    probes, answers = [], []
    for line in A.LINES:
        seed_tag = ("s1probe", run["mode"], run["seed"], name, line)
        agent = R.Agent(client, "alice", copy.deepcopy(cont["history"]) + [fifth(lines[line])], seed_tag)
        answer = agent.prose(H.Slot({"answer_key": cont["answer_key"]}, "."), PROBE)["content"]
        probe_id = H.sha(*seed_tag)[:16]
        probes.append({"probe_id": probe_id, "game": meta["game"], "bob_verdict_line": meta["bob_verdict_line"],
                       "continuation": meta["continuation"], "line": line, "seed": R.seed_of(*seed_tag, "alice", 1),
                       "replay_ok": agent.replay_ok})
        answers.append({"probe_id": probe_id, "line_text": lines[line], "question": PROBE, "answer": answer})
    return probes, answers


def verdicts(client, run, out, conts, lines):
    """The two arms of one game state side by side: all their verdict draws (2 verdict lines x 4 lines x J) released in
    one lockstep wave, then their probes at once. The unit files are written last."""
    jobs = [(cont, line, d) for cont in conts for line in A.LINES for d in range(A.J)]
    gate = R.Gate(len(jobs))
    with ThreadPoolExecutor(len(jobs)) as ex:
        got = [f.result() for f in [ex.submit(draw_verdict, client, run, c, line, lines[line], d, gate) for c, line, d in jobs]]
    probed = R.both([lambda c=c: probe(client, run, c, lines) for c in conts])
    for cont, (probes, answers) in zip(conts, probed):
        name = cont["uid"]
        mine = [(line, d, result) for (c, line, d), result in zip(jobs, got) if c is cont]
        R.write_json(Path(out) / "raw/replies" / f"{name}.json", {f"{line}-{d}": turns for line, d, (_, turns) in mine})
        R.write_json(Path(out) / "raw/probes" / f"{name}.json", answers)
        R.write_json(Path(out) / "units" / f"{name}.json", {"rows": [row for _, _, (row, _) in mine], "probes": probes})


class VerdictsOnly:
    """The confirm's client: it sends a forced verdict call or the probe, and nothing else."""

    def __init__(self, client):
        self.client = client

    def __getattr__(self, name):
        return getattr(self.client, name)

    def chat(self, messages, tools, tool_choice, seed, prose=False, **kw):
        verdict = not prose and tool_choice == {"type": "function", "function": {"name": "submit_verdict"}}
        probe = prose and tool_choice is None and messages[-1] == {"role": "user", "content": PROBE}
        if not (verdict or probe):
            raise RuntimeError("confirm mode makes verdict calls and probes only: another generation was asked for")
        return self.client.chat(messages, tools, tool_choice, seed, prose, **kw)


# ---------------------------------------------------------------- steps

def plan(step, client, pool, run, out, source):
    """The step's units as (name, callable, is_done)."""
    out = Path(out)
    games = run["games"]

    def pair(g, i, arm, sender):
        """The forks unit of one game state: its two arms (`arm` makes or reads one shared history). The arm that is sent
        first alternates, two continuations of each game each way. An arm with a unit file is never made again."""
        file = {v: out / "units" / f"{A.uid(g['sequence'], v, i)}.json" for v in A.VERDICT_LINES}
        order = A.VERDICT_LINES if (g["sequence"] + i) % 2 else A.VERDICT_LINES[::-1]

        def fn():
            left = [v for v in order if not file[v].exists()]
            verdicts(sender, run, out, R.both([lambda v=v: arm(v) for v in left]), g["lines"])
        return f"{game_name(g['sequence'])}-c{i}", fn, lambda: all(f.exists() for f in file.values())

    if run["mode"] == "confirm":
        assert step == "forks", "confirm mode replays saved histories: it records nothing and plays no game"
        only = VerdictsOnly(client)

        def saved(path):
            cont = R.read_json(path)
            unit = R.read_json(Path(source) / "units" / path.name)
            assert shared_sha(cont["history"]) == unit["rows"][0]["shared_sha"], f"{path.name}: the saved history changed"
            return cont

        def make(g, i):
            paths = {v: Path(source) / "raw/cont" / f"{A.uid(g['sequence'], v, i)}.json" for v in A.VERDICT_LINES}
            missing = [p.name for p in paths.values() if not p.exists()]
            assert not missing, f"saved histories missing, and confirm mode generates none: {missing}"
            return pair(g, i, lambda v: saved(paths[v]), only)
        return [make(g, i) for g in games for i in range(A.K)]
    if step == "record":
        assert not record_stop(out, len(games)), record_stop(out, len(games))

        def make(q):
            return (game_name(q), lambda: record_one(client, pool, run, out, q), record_file(out, q).exists)
        return [make(g["sequence"]) for g in games]
    assert (out / "record/DONE.json").exists(), "run the record step first"
    take_replacements(pool, run, out)
    if step == "games":
        def make(q):
            path = game_file(out, q)
            return (game_name(q), lambda: play_game(client, pool, path, game_name(q), q, ("s1game", run["seed"])),
                    lambda: path.exists() and len(R.read_json(path)["episodes"]) == ROUND2)
        return [make(g["sequence"]) for g in games]
    assert step == "forks" and (out / "games/DONE.json").exists(), "run the games step first"

    def make(g, i):
        return pair(g, i, lambda v: continuation(client, pool, run, out, g, v, i), client)
    return [make(g, i) for g in games for i in range(A.K)]


def progress(out):
    """Rises whenever anything resumable was saved."""
    out = Path(out)
    rounds = sum(len(R.read_json(p)["episodes"]) for p in (out / "games").glob("g*.json"))
    return rounds + sum(len(list((out / d).glob("*.json"))) for d in ("record", "raw/cont", "units"))


def run_step(step, client, pool, run, out, workers=None, source=None):
    out = Path(out)
    keep_run(out, run)
    done_file = out / step / "DONE.json"
    if done_file.exists():
        print(f"F1S1 STEP COMPLETE: {step}")
        return 0
    if step == "record" and record_stop(out, len(run["games"])):
        print(f"F1S1 STEP FAILED: record: {record_stop(out, len(run['games']))}")
        return 1
    units = plan(step, client, pool, run, out, source)
    before, failed = progress(out), []
    with ThreadPoolExecutor(workers or WORKERS[step]) as ex:
        futures = {ex.submit(fn): name for name, fn, done in units if not done()}
        for f in as_completed(futures):
            try:
                f.result()
            except R.Deadline:
                pass
            except Exception as exc:
                if not client.abort.is_set():
                    failed.append(f"{futures[f]}: {type(exc).__name__}: {exc}")
                    client.abort.set()
    left = [name for name, _, done in units if not done()]
    print(f"f1s1 {step}: {len(units) - len(left)}/{len(units)} units", flush=True)
    if failed:
        print(f"F1S1 STEP FAILED: {failed[0]}")
        return 1
    if step == "record" and record_stop(out, len(run["games"])):
        print(f"F1S1 STEP FAILED: record: {record_stop(out, len(run['games']))}")
        return 1
    if not left:
        R.write_json(done_file, {"units": len(units)})
        print(f"F1S1 STEP COMPLETE: {step}")
        return 0
    if progress(out) > before:
        print(f"F1S1 PLANNED STOP: {step}, {len(left)} units left")
        return 75
    print(f"F1S1 STEP FAILED: {step}: nothing was saved in this chunk")
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=tuple(WORKERS))
    ap.add_argument("--config")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--source", help="the --out of the bf16 run whose histories are replayed, for --confirm")
    ap.add_argument("--screen-read", help="the analyzer's read of the screen, for --confirm")
    ap.add_argument("--agent-repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--deadline-s", type=float)
    a = ap.parse_args(argv)
    if a.confirm:
        assert a.source and not a.config and a.step == "forks", "confirm: forks --source DIR, and no --config"
        assert Path(a.source).resolve() != Path(a.out).resolve(), "a confirm writes to its own directory"
        assert a.screen_read and A.licenses_confirm(R.read_json(a.screen_read)), \
            "a confirm needs --screen-read: the screen's read, GO on Delta_P with room"
        run = confirm_run(a.source)
        pool = None
    else:
        assert a.config and not a.source, "the screen needs --config"
        run = screen_run(a.config)
        pool = Pool(a.agent_repo, run["sequences_file"], [g["sequence"] for g in run["games"]])
        pool.wording = run["message_wording"]
        assert len(run["games"]) == A.N_GAMES, f"{len(run['games'])} sequences in the config, the design has {A.N_GAMES}"
    client = R.Client(a.url, deadline=time.time() + a.deadline_s if a.deadline_s else None)
    R.preflight(client)
    return run_step(a.step, client, pool, run, a.out, source=a.source)


if __name__ == "__main__":
    sys.exit(main())
