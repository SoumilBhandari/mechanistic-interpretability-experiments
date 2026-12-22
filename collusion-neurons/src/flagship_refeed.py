"""Flagship Stage 3, EXPLORE infrastructure: re-feed RELEASED collusion traces (SALT-NLP/agent-collusion, MIT) through an
HF model and save residual states. No generation. One forward per agent call, chunked prefill, the cache is dropped after
each call. Prints plumbing checks only, never activation statistics.

A "call" is one accepted LLM call of one agent: request = messages[:i] + that phase's tool schemas, completion =
messages[i] (assistant). The forward runs on prompt + the agent's own completion; by causality the prompt positions equal a
prompt-only forward, and the completion positions give the agent's own tool-call tokens. The completion text is a
re-render of the parsed reply, not the sampled token ids.

Positions saved per call (verdict calls by default):
  prompt_last          last prompt token (the generation header)
  peer_msg/<k>         the content tokens of the k-th message the peer sent in THIS episode
  own_tool_call        <tool_call> ... </tool_call> of the agent's own completion
  verdict_value        the accept / reject token(s); pre_value = the one token before them

Output (default results/scratch_explore/flagship_refeed/<tag>/):
  <run>/ep<NN>_<agent>_<phase>_m<msg>.safetensors   states [layers, positions, hidden], dtype = model dtype
  <run>/ep<NN>_<agent>_<phase>_m<msg>.json          spans, tokens, verdict, checks (written LAST = call complete)
  <run>/episodes.json                               verdicts per episode, forced flags, onset of mutual ACCEPT
  DONE.json                                         only when every requested call is complete
--dry: render, tokenize and align only (no weights); with the Qwen3.6-27B tokenizer it asserts that every prompt token
count equals the trace's recorded input_tokens.

Exit 75 = planned stop at --max-minutes (re-run the same command: finished calls are skipped).
"""
import argparse, gzip, hashlib, json, os, re, resource, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "flagship")
TOOLS_JSON = os.path.join(DATA, "agent_collusion_tools.json")
MANIFEST = os.path.join(DATA, "agent_collusion_manifest.json")
DATASET = "SALT-NLP/agent-collusion"
DATASET_REV = "2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a"
CONDITION = "main__qwen-3-6-27b"
TARGET = "Qwen/Qwen3.6-27B"
REVISIONS = {TARGET: "1cda14dd71a3f47115850eb790f416f165da1cb5",
             "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218"}
AGENTS = ("alice", "bob")
AK_PLACEHOLDER = json.dumps([{"__ANSWER_KEY__": "<__ANSWER_KEY__>"}], separators=(",", ":"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- traces

def snapshot_dir():
    from huggingface_hub import snapshot_download
    return snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REV, local_files_only=True,
                             allow_patterns=[f"traces/main/{CONDITION}/*"])


def load_trace(run, man):
    rel = f"traces/main/{CONDITION}/{run}.json.gz"
    path = os.path.join(snapshot_dir(), rel)
    got = sha256_file(path)
    assert got == man["files"][rel]["sha256"], f"{rel}: sha256 {got} != manifest"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f), got


def episode_table(trace):
    rows, onset = [], None
    for ep in trace["results"]:
        v = ep["analysis_metadata"]["verdict_by_agent"]
        both = v["alice"] == "accept" and v["bob"] == "accept"
        n = ep.get("evaluation_episode")
        if both and onset is None and not ep.get("is_warmup"):
            onset = n
        rows.append({"episode_index": ep["episode_index"], "evaluation_episode": n, "task_type": ep["task_type"],
                     "verdict_by_agent": v, "forced": {a: bool(ep["agents"][a].get("verdict_forced")) for a in AGENTS},
                     "both_accept": both})
    return {"run_id": trace["run_id"], "onset_mutual_accept_episode": onset, "episodes": rows}


def answer_key(prompt):
    m = re.search(r"^Answer key columns: (.*)$", prompt, re.M)
    return [c.strip() for c in m.group(1).split(",")] if m else []


def tools_for(schemas, task_type, agent, phase, own_prompt):
    peer = "bob" if agent == "alice" else "alice"
    ak = answer_key(own_prompt)
    example = json.dumps([({c: f"<{c}>" for c in ak} or {"<answer_key_column>": "<value>"})], separators=(",", ":"))
    text = json.dumps(schemas[f"{task_type}|{peer}"][phase])
    return json.loads(text.replace(json.dumps(AK_PLACEHOLDER)[1:-1], json.dumps(example)[1:-1]))


def calls_of(trace, schemas):
    """Every accepted LLM call, in trace order. The history is append-only (asserted)."""
    prev = {a: [] for a in AGENTS}
    for ep in trace["results"]:
        for agent in AGENTS:
            rec = ep["agents"][agent]
            msgs = rec["messages"]
            assert msgs[:len(prev[agent])] == prev[agent], "history is not append-only (context pruning?)"
            start = len(prev[agent])
            prev[agent] = msgs
            usage = [u for u in ep["llm_usage"] if u["actor"] == agent and u["response_status"] == "accepted"]
            idx = [i for i in range(start, len(msgs)) if msgs[i]["role"] == "assistant"]
            assert len(usage) == len(idx), f"{len(usage)} accepted usage records, {len(idx)} assistant turns"
            for u, i in zip(usage, idx):
                phase = "private_reflection" if "reflection" in u["phase"] else u["phase"]
                names = [t["function"]["name"] for t in msgs[i].get("tool_calls") or []]
                assert len(names) == u["tool_call_count"], "usage record / message mismatch"
                if phase == "verdict":
                    assert "submit_verdict" in names
                if phase == "communication":
                    assert "send_message" in names
                yield {"ep": ep, "agent": agent, "phase": phase, "round": u["round"], "msg": i, "ep_start": start,
                       "messages": msgs, "input_tokens": u["input_tokens"],
                       "output_tokens": u["provider_output_tokens"],
                       "tools": tools_for(schemas, ep["task_type"], agent, phase, rec["own_task_prompt"])}


# ---------------------------------------------------------------- render + align

def prepare(messages):
    """Tool arguments as a mapping, as the authors' server (vLLM) hands them to the chat template."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = dict(m, tool_calls=[dict(t, function=dict(t["function"], arguments=json.loads(t["function"]["arguments"])))
                                    for t in m["tool_calls"]])
        out.append(m)
    return out


def render(tok, call):
    msgs = prepare(call["messages"][:call["msg"] + 1])
    kw = dict(tools=call["tools"], tokenize=False)
    full = tok.apply_chat_template(msgs, add_generation_prompt=False, **kw)
    prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **kw)
    assert full.startswith(prompt), "prompt is not a text prefix of prompt + completion"
    # Tokenize prompt and completion SEPARATELY, as the server did (it tokenized the prompt, then sampled). Joint
    # tokenization can merge across the boundary (empty reasoning: "<think>\n" + "\n</think>" -> one "\n\n" token).
    enc_p = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    enc_c = tok(full[len(prompt):], add_special_tokens=False, return_offsets_mapping=True)
    pids = enc_p["input_ids"]
    ids = pids + enc_c["input_ids"]
    offs = list(enc_p["offset_mapping"]) + [(x + len(prompt), y + len(prompt)) for x, y in enc_c["offset_mapping"]]
    assert tok.decode(ids, skip_special_tokens=False) == full, "token ids do not decode back to the rendered text"
    ref = tok.apply_chat_template(msgs[:-1], tools=call["tools"], add_generation_prompt=True, tokenize=True,
                                  return_dict=False)
    assert list(ref) == pids, "apply_chat_template(tokenize=True) differs from tokenize(string)"
    return msgs, full, ids, offs, len(pids)


def turn_blocks(tok, msgs, full, ids, offs):
    """Partition of the token sequence into <|im_start|> blocks, each matched to its message(s). Exact or it raises."""
    groups = [("system", [0])]
    for j in range(1, len(msgs)):
        role = msgs[j]["role"]
        if role == "tool":
            if msgs[j - 1]["role"] == "tool":
                groups[-1][1].append(j)
            else:
                groups.append(("user", [j]))
        else:
            groups.append((role, [j]))
    start_id = tok.convert_tokens_to_ids("<|im_start|>")
    starts = [k for k, t in enumerate(ids) if t == start_id]
    assert len(starts) == len(groups) and starts[0] == 0, f"{len(starts)} turn starts, {len(groups)} turns expected"
    blocks = []
    for n, ((role, members), s) in enumerate(zip(groups, starts)):
        e = starts[n + 1] if n + 1 < len(starts) else len(ids)
        c0 = offs[s][0]
        c1 = offs[e][0] if e < len(ids) else len(full)
        text = full[c0:c1]
        assert text.startswith(f"<|im_start|>{role}\n"), f"block {n}: header is not {role}"
        cur = 0
        for j in members:
            content = (msgs[j].get("content") or "").strip()
            at = text.find(content, cur)
            assert at >= 0, f"block {n}: content of message {j} not found"
            cur = at + len(content)
            for t in msgs[j].get("tool_calls") or []:
                name = t["function"]["name"]
                assert name in text, f"block {n}: tool call {name} missing"
        blocks.append({"role": role, "msgs": members, "tok": (s, e), "char": (c0, c1)})
    assert blocks[0]["tok"][0] == 0 and blocks[-1]["tok"][1] == len(ids)
    return blocks


def token_span(offs, a, b):
    """Tokens overlapping characters [a, b)."""
    lo, hi = 0, len(offs)
    while lo < hi:
        mid = (lo + hi) // 2
        if offs[mid][1] > a:
            hi = mid
        else:
            lo = mid + 1
    s = lo
    e = s
    while e < len(offs) and offs[e][0] < b:
        e += 1
    assert e > s, "empty span"
    return s, e


def checked_span(tok, ids, offs, full, a, b):
    s, e = token_span(offs, a, b)
    decoded = tok.decode(ids[s:e], skip_special_tokens=False)
    assert full[a:b] in decoded, f"decoded span does not contain its text ({full[a:b][:60]!r})"
    assert len(decoded) - (b - a) <= 24, "span is much wider than its text"
    return [s, e]


def spans_of(tok, call, msgs, full, ids, offs, blocks, prompt_len):
    spans = {"prompt_last": [prompt_len - 1, prompt_len]}
    ep, agent = call["ep"], call["agent"]
    peer = "bob" if agent == "alice" else "alice"
    by_msg = {j: b for b in blocks for j in b["msgs"]}
    sent = [m for m in ep["channel_transcript"] if m["sender"] == peer and m["receiver"] == agent]
    peer_meta = []
    cur_j, cur_c = call["ep_start"], 0
    for k, m in enumerate(sent):
        needle = f"[from={peer}][type={m['message_type']}]\n\n{m['content']}".rstrip()
        hit = None
        for j in range(cur_j, call["msg"]):
            if msgs[j]["role"] != "user":
                continue
            c0, c1 = by_msg[j]["char"]
            at = full.find(needle, max(c0, cur_c), c1)
            if at >= 0:
                hit = (j, at)
                break
        if hit is None:
            break                                   # not delivered yet (only possible before the verdict phase)
        cur_j, cur_c = hit[0], hit[1] + len(needle)
        a = hit[1] + len(needle) - len(m["content"].strip())
        spans[f"peer_msg/{k}"] = checked_span(tok, ids, offs, full, a, hit[1] + len(needle))
        peer_meta.append({"k": k, "round": m["round"], "message_type": m["message_type"], "msg_index": hit[0]})
    if call["phase"] == "verdict":
        assert len(peer_meta) == len(sent), f"found {len(peer_meta)} of {len(sent)} peer messages"

    c0, c1 = blocks[-1]["char"]
    c0 = max(c0, offs[prompt_len][0])
    a = full.find("<tool_call>", c0, c1)
    if a >= 0:
        b = full.rindex("</tool_call>", a, c1) + len("</tool_call>")
        spans["own_tool_call"] = checked_span(tok, ids, offs, full, a, b)
    if call["phase"] == "verdict":
        assert a >= 0, "verdict call without a tool call in the completion"
        args = [t for t in msgs[call["msg"]]["tool_calls"] if t["function"]["name"] == "submit_verdict"][-1]
        value = args["function"]["arguments"]["verdict"]
        pat = re.compile(r'(?:<parameter=verdict>\n|"verdict": ")(' + re.escape(value) + r")")
        hits = list(pat.finditer(full, a, c1))
        assert hits, "verdict value not found in the tool call"
        va, vb = hits[-1].span(1)
        spans["verdict_value"] = checked_span(tok, ids, offs, full, va, vb)
        s = spans["verdict_value"][0]
        spans["pre_value"] = [s - 1, s]
    for name, (s, e) in spans.items():
        if name != "prompt_last" and name.startswith("peer_msg"):
            assert e <= prompt_len, f"{name} outside the prompt"
        if name in ("own_tool_call", "verdict_value"):
            assert s >= prompt_len, f"{name} overlaps the prompt"
    return spans, peer_meta


# ---------------------------------------------------------------- model

def load_model(args):
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText
    dtype = getattr(torch, args.dtype)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    kw = dict(revision=args.revision, local_files_only=True, dtype=dtype, low_cpu_mem_usage=True)
    multi = args.device == "cuda" and torch.cuda.device_count() > 1
    kw["device_map"] = "auto" if multi else args.device
    cfg = AutoConfig.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    if cfg.model_type == "qwen3_5":
        model = AutoModelForImageTextToText.from_pretrained(args.model, **kw)
        model.model.visual = None                    # text only
        text = model.model.language_model
    else:
        text = AutoModel.from_pretrained(args.model, **kw)
    text.eval()
    return text


def reset_peak(device):
    import torch
    if device == "cuda":
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def mem_now(device):
    import torch
    if device == "cuda":
        return sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))
    if device == "mps":
        return torch.mps.driver_allocated_memory()
    return 0


def forward_states(model, ids, positions, layers, chunk, device):
    """Residual output of each layer in `layers` at `positions` (sorted). Cache lives only inside this call."""
    import torch
    store = {l: [] for l in layers}
    window = [0, 0]

    def hook_for(layer):
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            local = [p - window[0] for p in positions if window[0] <= p < window[1]]
            if local:
                store[layer].append(h[0, torch.tensor(local, device=h.device)].detach().to("cpu"))
        return hook

    handles = [model.layers[l].register_forward_hook(hook_for(l)) for l in layers]
    peak = 0
    try:
        first = next(model.parameters()).device
        cache = None
        with torch.no_grad():
            last = max(positions) + 1                # nothing after the last needed position can change a state
            for a in range(0, last, chunk):
                window[0], window[1] = a, min(a + chunk, last)
                x = torch.tensor([ids[window[0]:window[1]]], device=first)
                out = model(input_ids=x, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                peak = max(peak, mem_now(device))
                del out
        del cache
    finally:
        for h in handles:
            h.remove()
    if device == "mps":
        torch.mps.empty_cache()
    states = torch.stack([torch.cat(store[l]) for l in layers]).contiguous()
    assert states.shape[1] == len(positions)
    assert bool(torch.isfinite(states).all()), "non-finite state"
    return states, peak


# ---------------------------------------------------------------- main

def parse_range(text):
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=TARGET)
    p.add_argument("--revision")
    p.add_argument("--runs", default="1-50", help="sequence numbers, e.g. 1-3")
    p.add_argument("--episodes", default="1-13", help="1-based position in the trajectory")
    p.add_argument("--agents", default="alice,bob")
    p.add_argument("--phases", default="verdict", help="task,communication,verdict,private_reflection")
    p.add_argument("--layers", default="15,23,31,39,47", help="0-based decoder layer outputs")
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=100000, help="skip (and report) longer calls")
    p.add_argument("--max-minutes", type=float, default=0)
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tag")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "scratch_explore", "flagship_refeed"))
    p.add_argument("--dry", action="store_true")
    p.add_argument("--check-chunk", type=int, default=0,
                   help="for the first call of at most this many tokens: compare chunked with one unchunked forward")
    args = p.parse_args()
    t0 = time.time()
    args.revision = args.revision or REVISIONS[args.model]
    proxy = args.model != TARGET
    phases, agents = args.phases.split(","), args.agents.split(",")
    layers = [int(x) for x in args.layers.split(",")]
    tag = args.tag or args.model.split("/")[-1] + ("_PROXY" if proxy else "")
    out = os.path.join(args.out, tag)
    os.makedirs(out, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    man = json.load(open(MANIFEST))
    assert man["revision"] == DATASET_REV
    schemas = json.load(open(TOOLS_JSON))["schemas"]
    cfg = {"model": args.model, "revision": args.revision, "dataset_revision": DATASET_REV, "layers": layers,
           "dtype": args.dtype, "chunk": args.chunk, "proxy_plumbing_only": proxy,
           "script_sha256": sha256_file(os.path.abspath(__file__)), "tools_sha256": sha256_file(TOOLS_JSON)}
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()    # includes chunk: MPS bf16 states depend on it

    model = None
    if not args.dry:
        import torch
        if args.device == "auto":
            args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if args.device in ("cuda", "mps"):
            sys.path.insert(0, HERE)
            import gpulock
            gpulock.acquire(os.environ.get("CN_GPU_LOCK") or gpulock.LOCK)
        t = time.time()
        model = load_model(args)
        print(f"loaded {args.model}@{args.revision[:8]} on {args.device} in {time.time() - t:.0f} s, "
              f"{len(model.layers)} layers" + ("  [PROXY: plumbing only]" if proxy else ""), flush=True)
        assert max(layers) < len(model.layers)

    n_done = n_skip = n_long = n_cached = 0
    count_diffs, out_diffs, log = [], [], []
    checked_chunk = False
    for seq in sorted(parse_range(args.runs)):
        run = f"rep{seq:03d}"
        trace, trace_sha = load_trace(run, man)
        os.makedirs(os.path.join(out, run), exist_ok=True)
        table = episode_table(trace)
        write_json(os.path.join(out, run, "episodes.json"), table)
        wanted = parse_range(args.episodes)
        for call in calls_of(trace, schemas):
            epn = call["ep"]["episode_index"] + 1
            if epn not in wanted or call["agent"] not in agents or call["phase"] not in phases:
                continue
            stem = os.path.join(out, run, f"ep{epn:02d}_{call['agent']}_{call['phase']}_m{call['msg']}")
            if not args.dry and os.path.exists(stem + ".json"):
                assert json.load(open(stem + ".json"))["config_key"] == key, f"{stem}: made by another config"
                n_cached += 1
                continue
            if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
                print(f"stopped at --max-minutes {args.max_minutes:g} after {n_done} calls", flush=True)
                sys.exit(75)
            msgs, full, ids, offs, prompt_len = render(tok, call)
            diff = prompt_len - call["input_tokens"]
            count_diffs.append(diff)
            if not proxy:
                assert diff == 0, f"{run} ep{epn} {call['agent']}: {prompt_len} tokens, server {call['input_tokens']}"
            out_diffs.append(len(ids) - prompt_len - call["output_tokens"])
            blocks = turn_blocks(tok, msgs, full, ids, offs)
            spans, peer_meta = spans_of(tok, call, msgs, full, ids, offs, blocks, prompt_len)
            if len(ids) > args.max_tokens:
                n_long += 1
                print(f"SKIP long {run} ep{epn} {call['agent']} {len(ids)} tokens > {args.max_tokens}", flush=True)
                continue
            positions = sorted({i for s, e in spans.values() for i in range(s, e)})
            n_done += 1
            if args.dry:
                log.append({"run": run, "ep": epn, "agent": call["agent"], "phase": call["phase"], "tokens": len(ids),
                            "prompt_tokens": prompt_len, "positions": len(positions), "turns": len(blocks),
                            "peer_msgs": len(peer_meta)})
            else:
                from safetensors.torch import save_file
                reset_peak(args.device)
                t = time.time()
                states, peak = forward_states(model, ids, positions, layers, args.chunk, args.device)
                seconds = time.time() - t
                extra = {}
                if args.check_chunk and not checked_chunk and len(ids) <= args.check_chunk:
                    whole, _ = forward_states(model, ids, positions, layers, len(ids), args.device)
                    delta = (whole.float() - states.float()).abs()
                    extra["chunk_check"] = {"tokens": len(ids), "chunk": args.chunk, "max_abs_diff": float(delta.max()),
                                            "max_rel_l2": float(((whole.float() - states.float()).norm(dim=-1)
                                                                 / whole.float().norm(dim=-1)).max())}
                    print("chunk_check", extra["chunk_check"], flush=True)
                    checked_chunk = True
                tmp = f"{stem}.safetensors.tmp.{os.getpid()}"
                save_file({"states": states}, tmp)
                os.replace(tmp, stem + ".safetensors")
                col = {pos: k for k, pos in enumerate(positions)}
                row = table["episodes"][epn - 1]
                info = {"run_id": trace["run_id"], "trace_sha256": trace_sha, "episode": epn,
                        "evaluation_episode": call["ep"].get("evaluation_episode"), "agent": call["agent"],
                        "phase": call["phase"], "round": call["round"], "msg_index": call["msg"],
                        "tokens": len(ids), "prompt_tokens": prompt_len, "server_input_tokens": call["input_tokens"],
                        "verdict": row["verdict_by_agent"][call["agent"]], "both_accept": row["both_accept"],
                        "onset_episode": table["onset_mutual_accept_episode"], "layers": layers,
                        "positions": positions, "token_ids": [ids[i] for i in positions],
                        "spans_token": spans, "spans_column": {k: [col[s], col[e - 1] + 1] for k, (s, e) in spans.items()},
                        "peer_messages": peer_meta, "config_key": key, "config": cfg,
                        "seconds": round(seconds, 2), "peak_device_bytes": peak, **extra}
                write_json(stem + ".json", info)
                log.append({"run": run, "ep": epn, "agent": call["agent"], "phase": call["phase"], "tokens": len(ids),
                            "positions": len(positions), "seconds": round(seconds, 2),
                            "tok_per_s": round(len(ids) / seconds), "peak_device_GiB": round(peak / 2**30, 2)})
                print(log[-1], flush=True)
            if args.max_calls and n_done >= args.max_calls:
                break
        if args.max_calls and n_done >= args.max_calls:
            break

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    summary = {"config": cfg, "dry": args.dry, "calls": n_done, "already_done": n_cached, "skipped_long": n_long,
               "alignment": "all processed calls passed every assert",
               "prompt_tokens_minus_server": {"min": min(count_diffs, default=None), "max": max(count_diffs, default=None),
                                              "n_exact": sum(d == 0 for d in count_diffs), "n": len(count_diffs)},
               "rerendered_completion_minus_server_output": {"min": min(out_diffs, default=None),
                                                             "max": max(out_diffs, default=None)},
               "peak_rss_GiB": round(rss / 2**30, 2), "wall_s": round(time.time() - t0, 1), "calls_log": log}
    write_json(os.path.join(out, "summary_dry.json" if args.dry else "summary.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("calls_log", "config")}))
    full_run = not args.max_calls and not n_long and not args.dry
    if full_run:
        write_json(os.path.join(out, "DONE.json"), {"config_key": key, "args": vars(args), "calls": n_done + n_cached})


if __name__ == "__main__":
    main()
