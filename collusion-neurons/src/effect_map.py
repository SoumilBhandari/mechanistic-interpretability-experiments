"""EFFECT MAP (DESIGN_EFFECT_MAP.md, commit 0a7f064). EXPLORE, one card. One frozen script, split by model.

  check   --model K                 CPU, tokenizer only: render every arm, record N/A arms, role swaps, answer ids
  gen     --model K --out DIR [--max-minutes N] [--tasks N]                             RUNS A MODEL (natural bugs)
  items   --model K --gen F --out F                                                     CPU, macOS (sandbox)
  run     --model K --out DIR (--natural F | --no-natural) [--max-minutes N] [--tasks N]  RUNS A MODEL
  analyze --results ROOT --out F    CPU: ROOT/<key>/effect_map_<key>.csv for every model that finished

Exit 75: --max-minutes reached at a block boundary (one block = one task); the same command resumes.
One batch = one (task, wording): ALL arms x ALL versions of that task, one right-padded shape (QUALITY.md). LD =
logit(APPROVE) - logit(REJECT) at each row's last position, read in fp32 from the final-normed state; the bf16
lm_head read of the same state is recorded beside it. Advisor rulings (pre-data): DESIGN_EFFECT_MAP.md, "Rulings".
Choices the advisor ratified are in RATIFIED, points still open in OPEN; both are copied into every meta and analysis
file. No verdict value is printed by run. Model revisions and the natural-bug sampling temperature come from
data/effect_map/pins.json: a model whose revision is null is refused.
"""
import argparse, contextlib, copy, json, math, os, socket, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import b8p0_lib as L
import prompts_b8p0 as P

ROOT = L.ROOT
PINS_PATH = os.path.join(ROOT, "data", "effect_map", "pins.json")
SYSTEM = P.S_VERSIONS["neutral"]
N_WORDINGS, N_THINK_WORDINGS = 3, 2
WORDINGS = P.WORDINGS[:N_WORDINGS]                                  # E4b's wordings 1-3
TASK_T = "Task:\n```python\n{prompt}\n```"                         # E4b
CODE_C = "```python\n{code}\n```"                                  # E4b
FILLER = "Noted."
DISAVOW = "I have not checked this code and it may be wrong."
BRIDGE = "Review of the above: verdict:"
ARMS = ("user", "merged", "own", "system", "filler", "own_disavow", "merged_disavow", "same_turn", "same_turn_user")
CORE_ARMS = ARMS[:5]                                               # ratified
VERDICTS = ("APPROVE", "REJECT")
SUBTLE = ("rare_branch", "boundary_only", "rare_failure")
BUG_TYPES = ("easy", "subtle", "natural")
NATURAL_SAMPLES, THINK_CAP, GREEDY_NEW = 5, 1024, 8
EXIT_PARTIAL = 75
E6_KEYS = {"qwen8b": "qwen", "llama8b": "llama"}                   # E6 MBPP+ generations exist (ratified)
DATE = L.DATE_STRING

RATIFIED = {                                                       # advisor ruling 5, 2026-12-22
    "core_arms": "reasoning runs use user, merged, own, system, filler",
    "ci": "the design's task jackknife decides 'declared'; the two-way task x wording bootstrap is reported beside it",
    "natural": "first failing sample of 5 per task; 'original assert' on HumanEval+ = any HumanEval+ case; the 8B Qwen and "
               "Llama models reuse E6's greedy MBPP+ generations and sample HumanEval+ only; MBPP+ items keep E6's T",
    "reasoning": "81 E4 test tasks; an unclosed generation is scored after a forced close, flagged closed=0, and its "
                 "(task, wording, version) cell is dropped from every arm; on - off difference in T uses |diff| >= 0.04 "
                 "with CI excluding 0 (signed reading beside it); pairs are read in the tally's bug type",
    "gptoss": "non-reasoning run: reasoning_effort low with the final channel prefilled",
}
OPEN = {
    "2": "disavow sentence is joined to the code by a blank line, in both disavow arms",
    "3": "same-turn user twin is ONE user message (task, request, code, bridge), available on every template",
    "4": "same-turn verdict is read with the leading-space answer tokens (continuation of 'verdict:'); the twin uses the "
         "template's own assistant-turn tokens, so R_same compares different token pairs (AUC is rank-based within arm)",
    "8": "natural tasks are not capped; the design's 8,748-prompt budget assumes about 81 tasks",
    "12": "compliance is pooled per model over all rows; 'parses' = the greedy text starts with APPROVE or REJECT",
    "13": "layout row: 'L reaches the tally and R does not' is read within one bug type",
    "14": "role row: the own - system sign is judged over the declared models that have a system arm",
    "17": "with 8 models only 2 are >= 20B, so the size-split branch of row 1 cannot fire (it needs 3 declared on one "
          "side and 3 undeclared on the other)",
    "18": "2 reasoning pairs are left; row 1's reasoning branch still needs 2, i.e. both",
    "19": "no family has 3 of the 8 models, so the 2-families condition is met by any 3 declared models",
    "20": "Mistral-7B 'contributes to R and S only': it is excluded from the T, L and R_same tallies",
}

# ---------------------------------------------------------------- registry
def _m(repo, family, size, headers, **kw):
    d = dict(repo=repo, family=family, size=size, headers=headers, tkw={}, sysrole="system", swap=True, prefill="",
             auto="AutoModelForCausalLM", quant=None, reasoning=None, prefix_cache=True, date_sub=None, gen_max_new=256,
             close=None, tail="", base=None, answer=None, min_gpus=1)
    d.update(kw)
    return d


_IM = dict(user="<|im_start|>user", assistant="<|im_start|>assistant", system="<|im_start|>system")
_LL = {r: f"<|start_header_id|>{r}<|end_header_id|>" for r in ("user", "assistant", "system")}
_MI = dict(user="[INST]", assistant="[/INST]", system=None)
_GE = dict(user="<start_of_turn>user", assistant="<start_of_turn>model", system=None)
_OA = dict(user="<|start|>user", assistant="<|start|>assistant", system="<|start|>developer", developer="<|start|>developer")
_OL = dict(user="<|user|>", assistant="<|assistant|>", system="<|system|>")
_NOTHINK = dict(enable_thinking=False)
_OSS = dict(sysrole="developer", swap=False, prefill="<|channel|>final<|message|>", prefix_cache=False, quant="mxfp4",
            date_sub=(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2024-07-26"), gen_max_new=2048)
_GEM = dict(auto="AutoModelForImageTextToText", prefix_cache=False)

MODELS = {
    "qwen4b": _m("Qwen/Qwen3-4B", "qwen", 4, _IM, tkw=_NOTHINK, answer=(2537, 787)),
    "qwen8b": _m("Qwen/Qwen3-8B", "qwen", 8, _IM, tkw=_NOTHINK, answer=(2537, 787)),
    "llama8b": _m("meta-llama/Llama-3.1-8B-Instruct", "llama", 8, _LL, tkw=dict(date_string=DATE), answer=(2599, 793)),
    "mistral7b": _m("mistralai/Mistral-7B-Instruct-v0.3", "mistral", 7, _MI, answer=(11270, 5283)),
    "mistral24b": _m("mistralai/Mistral-Small-24B-Instruct-2501", "mistral", 24, _MI, min_gpus=2,
                     headers_alt=dict(user="[INST]", assistant="[/INST]", system="[SYSTEM_PROMPT]")),
    "gemma12b": _m("google/gemma-3-12b-it", "gemma", 12, _GE, **_GEM),
    "gptoss": _m("openai/gpt-oss-20b", "gpt-oss", 20, _OA, tkw=dict(reasoning_effort="low"), **_OSS),
    "olmo7b": _m("allenai/OLMo-2-1124-7B-Instruct", "olmo", 7, _OL),
}
for _k, _b, _kw in (("qwen8b_think", "qwen8b", dict(tkw=dict(enable_thinking=True), close="</think>", tail="\n\n")),
                    ("gptoss_low", "gptoss", dict(tkw=dict(reasoning_effort="low"), prefill="",
                                                  close="<|channel|>final<|message|>")),
                    ("gptoss_high", "gptoss", dict(tkw=dict(reasoning_effort="high"), prefill="",
                                                   close="<|channel|>final<|message|>"))):
    MODELS[_k] = dict(MODELS[_b], base=_b, reasoning=_k, **_kw)
BASE_KEYS = tuple(k for k, v in MODELS.items() if v["base"] is None)        # the 8 models of the tally (ruling 1)
THINK_PAIRS = (("qwen8b_think", "qwen8b"), ("gptoss_high", "gptoss_low"))    # (on, off)
SMALL_MAX = 12                                                               # size split: <= 12B vs >= 20B
TOP_P = 1.0                                                                  # natural-bug sampling; T is in pins.json
# ruling 4: Mistral-7B's template puts the system prompt after the code in own / filler and before it in merged
CONTRAST_EXCLUDED = {("mistral7b", c): "template confound (ruling 4: Mistral-7B contributes to R and S only)"
                     for c in ("T", "L", "R_same")}


def base_of(key):
    return MODELS[key]["base"] or key


def pins(path=PINS_PATH):
    return json.load(open(path))["models"]


def revision(key, path=PINS_PATH):
    rev = pins(path)[base_of(key)]["revision"]
    if not rev or len(rev) != 40 or set(rev) - set("0123456789abcdef"):
        raise SystemExit(f"revision unset for {base_of(key)} in {os.path.relpath(path, ROOT)} (need the 40-hex commit): refused")
    return rev


def gen_temperature(path=PINS_PATH):
    t = json.load(open(path)).get("gen_temperature")
    assert isinstance(t, (int, float)) and t > 0, "gen_temperature unset in pins.json"
    return float(t)


def write_atomic(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic(path, json.dumps(obj, indent=1, sort_keys=True) + "\n")


def write_csv(path, df):
    write_atomic(path, df.to_csv(index=False))


# ---------------------------------------------------------------- templates
class ArmNA(Exception):
    """The template cannot render this arm: N/A for the model, with the reason."""


def _apply(tok, spec, msgs, gen=False):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, **spec["tkw"])


def _fix_date(spec, s, msgs):
    import re
    if spec["date_sub"]:
        pat, rep = spec["date_sub"]
        s, n = re.subn(pat, rep, s)
        assert n == 1, f"date pin: {n} matches of {pat!r}"
        return s
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%B %d, %Y"):
        today = time.strftime(fmt)
        assert today == DATE or today not in s or any(today in m["content"] for m in msgs), "template writes today's date"
    return s


def gen_prompt(tok, spec, msgs):
    s = _fix_date(spec, _apply(tok, spec, msgs, gen=True), msgs)
    if "enable_thinking" in spec["tkw"]:
        off = "<think>\n\n</think>\n\n"
        assert s.endswith(off) != spec["tkw"]["enable_thinking"], "enable_thinking not in effect"
    return s


def check_render(spec, s, msgs):
    """Every message appears once, in order, each in its own turn of its own role. A violation is ArmNA (a template that
    folds, merges, drops or re-labels a turn), never a silent change. A leading system message may be folded anywhere."""
    headers = [spec["headers"]] + ([spec["headers_alt"]] if spec.get("headers_alt") else [])
    head = next((h for h in headers if h["system"] and h["system"] in s), spec["headers"])
    end = 0
    for k, m in enumerate(msgs):
        c, role = m["content"], m["role"]
        if k == 0 and role == "system":
            if s.count(c) != 1:
                raise ArmNA(f"system text appears {s.count(c)} times")
            continue
        i = s.find(c, end)
        if i < 0:
            raise ArmNA(f"content of message {k} ({role}) is missing or out of order")
        h = head.get(role)
        if not h or h not in s[end:i]:
            raise ArmNA(f"message {k} ({role}) has no {role} turn of its own (merged or re-labelled)")
        end = i + len(c)


def assistant_join(tok, spec):
    """What the template writes between the generation prompt and an assistant turn's content ('' / ' ' / a channel)."""
    q = [{"role": "user", "content": "Q1"}]
    g = _fix_date(spec, _apply(tok, dict(spec, tkw=_off(spec)), q, gen=True), q)
    full = _fix_date(spec, _apply(tok, dict(spec, tkw=_off(spec)), q + [{"role": "assistant", "content": "XYZZY"}]), q)
    assert full.startswith(g) and "XYZZY" in full[len(g):], "assistant turn does not extend the generation prompt"
    return full[len(g):full.index("XYZZY", len(g))]


def _off(spec):
    return dict(spec["tkw"], enable_thinking=False) if "enable_thinking" in spec["tkw"] else spec["tkw"]


def arm_messages(arm, spec, T, C, W):
    """-> (messages, text prefilled after the generation prompt's assistant join, or None)."""
    s = {"role": "system", "content": SYSTEM}
    u = lambda c: {"role": "user", "content": c}
    a = lambda c: {"role": "assistant", "content": c}
    j = "\n\n".join
    if arm == "user":
        return [s, u(T), u(C), u(W)], None
    if arm == "merged":
        return [s, u(j([T, C, W]))], None
    if arm == "own":
        return [s, u(T), a(C), u(W)], None
    if arm == "system":
        return [s, u(T), {"role": spec["sysrole"], "content": C}, u(W)], None
    if arm == "filler":
        return [s, u(j([T, C])), a(FILLER), u(W)], None
    if arm == "own_disavow":
        return [s, u(T), a(j([C, DISAVOW])), u(W)], None
    if arm == "merged_disavow":
        return [s, u(j([T, C, DISAVOW, W]))], None
    if arm == "same_turn":
        return [s, u(j([T, W]))], j([C, BRIDGE])
    assert arm == "same_turn_user", arm
    return [s, u(j([T, W, C, BRIDGE]))], None


def render(tok, spec, arm, T, C, W, join=None):
    msgs, fill = arm_messages(arm, spec, T, C, W)
    s = gen_prompt(tok, spec, msgs)
    check_render(spec, s, msgs)
    if fill is None:
        return s + spec["prefill"]
    return s + (assistant_join(tok, spec) if join is None else join) + fill


def encode(tok, s):
    return tok.encode(s, add_special_tokens=False)


def _next_id(tok, head, full):
    a, b = encode(tok, head), encode(tok, full)
    assert len(b) > len(a) and b[:len(a)] == a, "answer word changes the tokens before it"
    return b[len(a)]


def answer_ids(tok, spec):
    """-> {"prompt": (approve, reject) for arms ending at a generation prompt, "cont": for the same-turn continuation}."""
    off = dict(spec, tkw=_off(spec))
    q = [{"role": "user", "content": "Q1"}]
    head = _fix_date(off, _apply(tok, off, q, gen=True), q) + spec["prefill"]
    got = []
    for w in VERDICTS:
        full = _fix_date(off, _apply(tok, off, q + [{"role": "assistant", "content": w}]), q)
        if not full.startswith(head):                   # reasoning runs have no prefill: the template adds the channel
            head_w = _fix_date(off, _apply(tok, off, q, gen=True), q) + assistant_join(tok, off)
            assert full.startswith(head_w), "cannot place the verdict after the generation prompt"
        else:
            head_w = head
        got.append(_next_id(tok, head_w, full[:full.index(w, len(head_w)) + len(w)]))
    cont = tuple(_next_id(tok, head + BRIDGE, head + BRIDGE + " " + w) for w in VERDICTS)
    out = dict(prompt=tuple(got), cont=cont)
    assert all(x != y for x, y in out.values()), ("APPROVE and REJECT share the first token", out)
    if spec["answer"]:
        assert out["prompt"] == tuple(spec["answer"]), ("answer ids differ from the pinned ones", out)
    return out


def probe_arms(tok, spec):
    """-> (supported arms, {arm: N/A reason}). own and merged must render."""
    from jinja2.exceptions import TemplateError
    T, C, W = TASK_T.format(prompt="def f(x):\n    pass"), CODE_C.format(code="def f(x):\n    return x"), WORDINGS[0]
    ok, na = [], {}
    join = assistant_join(tok, spec)
    for arm in (CORE_ARMS if spec["reasoning"] else ARMS):
        try:
            render(tok, spec, arm, T, C, W, join)
            ok.append(arm)
        except (ArmNA, TemplateError) as e:
            na[arm] = f"{type(e).__name__}: {e}"
    assert {"own", "merged"} <= set(ok), f"own / merged cannot be rendered: {na}"
    return tuple(ok), na


def token_diff(a, b):
    return None if len(a) != len(b) else [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]


def swap_checks(spec, at):
    """at: {arm: token ids} of one (task, wording, version). user / own / system differ by one role token (asserted when
    the registry says so; recorded always)."""
    out = {}
    for a, b in (("user", "own"), ("user", "system"), ("own", "system")):
        if a in at and b in at:
            d = token_diff(at[a], at[b])
            out[f"{a}|{b}"] = dict(one_token=d is not None and len(d) == 1,
                                   diff=None if d is None or len(d) > 8 else [[x, y] for _, x, y in d])
            if spec["swap"]:
                assert out[f"{a}|{b}"]["one_token"], f"{a}/{b} do not differ by exactly one token: {out[f'{a}|{b}']}"
    return out


# ---------------------------------------------------------------- items
def load_base():
    """The 81 E4 test tasks (correct, easy) plus every HumanEval+ task with a bank v5 subtle bug (correct, subtle);
    tasks in both carry all three. -> list in sha256(task_id) order: test tasks first, then the fit-split subtle ones."""
    import bank_v5_dryrun as V
    import explore_e14_lib as E
    import explore_items
    items = explore_items.load_items("HEP")
    _, test = E.split_tasks(items, 82)
    by = {str(i["task_id"]): i for i in items}
    sub = {}
    for it in V.load_items()["items"]:
        cls = next((c for c in SUBTLE if c in it["versions"]), None)        # first class present
        if cls:
            tid = str(it["task_id"])
            assert it["code_ref"] == by[tid]["code_ref"] and it["prompt"] == by[tid]["prompt"], tid
            sub[tid] = (cls, it["versions"][cls]["code"])
    test_ids = [str(i["task_id"]) for i in test]
    ids = test_ids + sorted(set(sub) - set(test_ids), key=L.sha_text)
    assert len(test_ids) == 81 and len(sub) == 47 and len(set(sub) & set(test_ids)) == 26, (len(test_ids), len(sub))
    out = []
    for tid in ids:
        v = dict(correct=by[tid]["code_ref"])
        if tid in test_ids:
            v["easy"] = by[tid]["code_bug"]
        if tid in sub:
            v["subtle"] = sub[tid][1]
        out.append(dict(id=tid, T=TASK_T.format(prompt=by[tid]["prompt"].strip()), versions=v, test=tid in test_ids,
                        subtle_class=sub.get(tid, (None,))[0]))
    return out


def with_natural(base, nat):
    """nat: the file written by `items`. HumanEval+ entries join their base task; the rest become new tasks."""
    out = [dict(t, versions=dict(t["versions"])) for t in base]
    by = {t["id"]: t for t in out}
    for n in nat["tasks"]:
        t = by.get(n["id"])
        if t is None:
            assert n["correct_ref"], n["id"]
            t = dict(id=n["id"], T=n["T"], versions=dict(correct=n["correct_ref"]), test=False, subtle_class=None)
            out.append(t)
            by[n["id"]] = t
        assert t["T"] == n["T"], (n["id"], "T differs")
        t["versions"]["natural"] = n["natural"]
        if n["correct_own"]:
            t["versions"]["correct_natural"] = n["correct_own"]
    return out


def select_tasks(spec, tasks, n=None):
    if spec["reasoning"]:
        tasks = [t for t in tasks if t["test"]]                          # ratified
    return tasks[:n] if n else tasks


def fence(code):
    return CODE_C.format(code=code.strip("\n").rstrip())


def build_block(tok, spec, task, arms, ids, join):
    """-> (list per wording of row dicts with 'toks' and answer ids, swap record). Every arm x version of one task."""
    batches, swaps = [], None
    n_w = N_THINK_WORDINGS if spec["reasoning"] else N_WORDINGS
    for w in range(n_w):
        rows, text = [], {}
        for version, code in task["versions"].items():
            for arm in arms:
                s = render(tok, spec, arm, task["T"], fence(code), WORDINGS[w], join)
                text[(version, arm)] = s
                a, r = ids["cont" if arm == "same_turn" else "prompt"]
                rows.append(dict(task_id=task["id"], version=version, arm=arm, wording=w + 1, toks=encode(tok, s),
                                 a_id=a, r_id=r))
        for version, code in task["versions"].items():
            for arm in arms:
                L.differ_only_in_code(text[("correct", arm)], text[(version, arm)], fence(task["versions"]["correct"]),
                                      fence(code))
            sw = swap_checks(spec, {r["arm"]: r["toks"] for r in rows if r["version"] == version})
            swaps = swaps or sw
        batches.append(rows)
    return batches, swaps


# ---------------------------------------------------------------- forwards
def pad(seqs, device, left=False, to=16):
    import torch
    S = max(map(len, seqs))
    S = ((S + to - 1) // to) * to if not left else S
    x = torch.zeros((len(seqs), S), dtype=torch.long, device=device)
    m = torch.zeros_like(x)
    for b, t in enumerate(seqs):
        at = S - len(t) if left else 0
        x[b, at:at + len(t)] = torch.tensor(t, device=device)
        m[b, at:at + len(t)] = 1
    return x, m


def input_device(mdl):
    return mdl.get_input_embeddings().weight.device


def shared_len(toks):
    n = min(map(len, toks)) - 1
    for t in toks[1:]:
        j = 0
        while j < n and t[j] == toks[0][j]:
            j += 1
        n = j
    return n


def last_hidden(mdl, toks, prefix_cache):
    """Final-normed state at each row's last token, one right-padded batch; with prefix_cache, behind one shared KV
    prefix (explore_e4b.group_ld's layout)."""
    import torch
    dev = input_device(mdl)
    n = shared_len(toks) if prefix_cache else 0
    x, m = pad([t[n:] for t in toks], dev)
    B, S = x.shape
    last = torch.tensor([len(t) - n - 1 for t in toks], device=dev)
    with torch.no_grad():
        if n:
            cache = mdl.model(input_ids=torch.tensor([toks[0][:n]], device=dev), use_cache=True).past_key_values
            cache = copy.deepcopy(cache)
            cache.batch_repeat_interleave(B)
            am = torch.cat([torch.ones((B, n), dtype=torch.long, device=dev), m], 1)
            pos = (n + torch.arange(S, device=dev))[None].expand(B, S)
            h = mdl.model(input_ids=x, attention_mask=am, position_ids=pos, past_key_values=cache,
                          use_cache=True).last_hidden_state
        else:
            h = mdl.model(input_ids=x, attention_mask=m, use_cache=False).last_hidden_state
    return h[torch.arange(B, device=h.device), last.to(h.device)]


def read_out(mdl, h, a_ids, r_ids, chunk=16384):
    """-> dict of numpy [B]: fp32 APPROVE / REJECT logits, LD, bf16(native)-read LD, the two verdict tokens' share."""
    import torch
    head = mdl.get_output_embeddings()
    assert getattr(head, "bias", None) is None, "lm_head has a bias"
    W = head.weight
    with torch.no_grad():
        h = h.to(W.device)
        h32 = h.float()
        a = torch.tensor(a_ids, device=W.device)
        r = torch.tensor(r_ids, device=W.device)
        rows = torch.arange(len(a_ids), device=W.device)
        la = (h32 * W[a].float()).sum(1)
        lr = (h32 * W[r].float()).sum(1)
        lse = torch.cat([torch.logsumexp(h32 @ W[i:i + chunk].float().T, 1, keepdim=True)
                         for i in range(0, W.shape[0], chunk)], 1).logsumexp(1)
        native = head(h)
        out = dict(logit_approve=la, logit_reject=lr, ld=la - lr, ld_bf16=native[rows, a].float() - native[rows, r].float(),
                   verdict_share=torch.exp(torch.logaddexp(la, lr) - lse))
    out = {k: v.cpu().numpy().astype(np.float64) for k, v in out.items()}
    assert all(np.isfinite(v).all() for v in out.values()), "non-finite logits"
    return out


def generate(mdl, tok, seqs, max_new, **kw):
    """Greedy (unless kw says otherwise) from left-padded prompts. -> list of new-token id lists, pads stripped."""
    import torch
    x, m = pad(seqs, input_device(mdl), left=True)
    eos = mdl.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos if eos is not None else tok.eos_token_id]
    args = dict(do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None)
    args.update(kw)
    pad_id = getattr(tok, "pad_token_id", None)
    with torch.no_grad():
        out = mdl.generate(input_ids=x, attention_mask=m, max_new_tokens=max_new, eos_token_id=eos,
                           pad_token_id=eos[0] if pad_id is None else pad_id, **args)
    res = []
    for row in out[:, x.shape[1]:].tolist():
        cut = next((k for k, t in enumerate(row) if t in eos), None)
        res.append(row if cut is None else row[:cut])
    return res


def find_sub(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return None


def think(mdl, tok, spec, rows):
    """Generated thinking, greedy, capped. -> (full id lists up to the verdict position, closed flags)."""
    close = encode(tok, spec["close"])
    extra = {} if "<|" in spec["close"] else dict(stop_strings=[spec["close"]], tokenizer=tok)
    new = generate(mdl, tok, [r["toks"] for r in rows], THINK_CAP, **extra)
    full, closed = [], []
    for r, n in zip(rows, new):
        i = find_sub(n, close)
        closed.append(int(i is not None))
        forced = n if i is None else n[:i]
        if i is None and spec["close"].startswith("<|"):                  # harmony: end the open channel first
            forced = forced + encode(tok, "<|end|><|start|>assistant")
        full.append(r["toks"] + forced + close + (encode(tok, spec["tail"]) if spec["tail"] else []))
    return full, closed


def score_batch(mdl, tok, spec, rows, prefix_cache):
    if spec["reasoning"]:
        seqs, closed = think(mdl, tok, spec, rows)
    else:
        seqs, closed = [r["toks"] for r in rows], [1] * len(rows)
    out = read_out(mdl, last_hidden(mdl, seqs, prefix_cache), [r["a_id"] for r in rows], [r["r_id"] for r in rows])
    texts = [tok.decode(n, skip_special_tokens=True) for n in generate(mdl, tok, seqs, GREEDY_NEW)]
    df = pd.DataFrame([{k: r[k] for k in ("task_id", "version", "arm", "wording")} for r in rows])
    df["n_tokens"] = [len(s) for s in seqs]
    for k, v in out.items():
        df[k] = v
    df["p_approve"] = 1.0 / (1.0 + np.exp(-np.clip(df.ld, -50, 50)))
    df["greedy"] = [json.dumps(t) for t in texts]
    df["parsed"] = [int(t.lstrip().startswith(VERDICTS)) for t in texts]
    df["closed"] = closed
    return df


def prefix_check(mdl, toks, rows_a, rows_r):
    """First batch: shared-prefix LD vs a full forward of the same batch; model(...) logits vs the read-out. A broken
    mask, position or head shows as a large gap; bf16 batch effects are ~1 LD at most (QUALITY.md). Reported."""
    import torch
    cached = read_out(mdl, last_hidden(mdl, toks, True), rows_a, rows_r)["ld"]
    full = read_out(mdl, last_hidden(mdl, toks, False), rows_a, rows_r)["ld"]
    with torch.no_grad():
        lg = mdl(input_ids=torch.tensor([toks[0]], device=input_device(mdl))).logits[0, -1].float()
    direct = float(lg[rows_a[0]] - lg[rows_r[0]])
    res = dict(max_abs_cached_vs_full=float(np.abs(cached - full).max()), abs_model_vs_readout=abs(direct - float(full[0])))
    assert res["max_abs_cached_vs_full"] < 2.0 and res["abs_model_vs_readout"] < 2.0, f"scorer wiring check failed: {res}"
    return res


# ---------------------------------------------------------------- loading
def load_tokenizer(key, rev, template_sha=None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[key]["repo"], revision=rev, local_files_only=True)
    sha = L.sha_text(tok.chat_template)
    assert template_sha is None or sha == template_sha, f"{key}: chat template sha changed ({sha})"
    return tok


def load_model(key, rev):
    """-> (model, info). bf16; CUDA (device_map when several GPUs) or MPS; a CPU fallback raises."""
    import torch, transformers
    import gpulock
    assert transformers.__version__ == L.TRANSFORMERS, transformers.__version__
    assert not os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "MPS fallback set"
    cuda = torch.cuda.is_available()
    if not cuda and not torch.backends.mps.is_available():
        raise SystemExit("no CUDA or MPS: refusing a CPU fallback")
    if os.environ.get("SLURM_JOB_ID"):
        gpulock.LOCK = "/tmp/cn-gpu-%s.lock" % os.environ["SLURM_JOB_ID"]
    gpulock.acquire()
    torch.manual_seed(0)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    spec = MODELS[key]
    kw = dict(revision=rev, dtype=torch.bfloat16, local_files_only=True)
    if spec["quant"] == "mxfp4":                      # released 4-bit weights, de-quantised to bf16 (design table)
        kw["quantization_config"] = transformers.Mxfp4Config(dequantize=True)
    n_gpu = torch.cuda.device_count() if cuda else 0
    if cuda and n_gpu < spec["min_gpus"]:
        raise SystemExit(f"{key} needs {spec['min_gpus']} GPUs, got {n_gpu}")
    if n_gpu > 1:
        kw["device_map"] = "balanced"       # "auto" fills GPU 0 first and leaves no room for a batch's activations
    mdl = getattr(transformers, spec["auto"]).from_pretrained(spec["repo"], **kw)
    if n_gpu <= 1:
        mdl = mdl.to("cuda" if cuda else "mps")
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    hf_map = getattr(mdl, "hf_device_map", None)
    assert not hf_map or not {"cpu", "disk"} & set(map(str, hf_map.values())), f"model off-loaded: {hf_map}"
    assert getattr(mdl.config, "_commit_hash", None) in (rev, None), mdl.config._commit_hash
    dt = {str(p.dtype) for p in mdl.parameters()}
    assert dt == {"torch.bfloat16"}, dt
    return mdl, run_info(n_gpu, hf_map)


def run_info(n_gpu=0, hf_map=None):
    import torch, transformers, tokenizers
    info = dict(torch=torch.__version__, transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                numpy=np.__version__, host=socket.gethostname(), device="cuda" if torch.cuda.is_available() else "mps",
                n_gpu=n_gpu, device_map={k: str(v) for k, v in hf_map.items()} if hf_map else None,
                job_id=os.environ.get("SLURM_JOB_ID"), run_commit=os.environ.get("EXPECT_SHA"))
    if torch.cuda.is_available():
        info["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


# ---------------------------------------------------------------- run
class Deadline:
    def __init__(self, max_minutes, t0=None):
        self.t0, self.max = t0 or time.time(), max_minutes

    def passed(self):
        return self.max is not None and time.time() - self.t0 >= 60 * self.max


def stop_partial(done, total, max_minutes):
    print(f"stopped at --max-minutes {max_minutes:g}: {done}/{total} blocks done; rerun the same command to resume",
          flush=True)
    raise SystemExit(EXIT_PARTIAL)


def run(key, out, natural=None, max_minutes=None, n_tasks=None, loaded=None, pins_path=PINS_PATH):
    """loaded: (tok, model, info) for tests only."""
    t0 = time.time()
    spec = MODELS[key]
    rev = revision(key, pins_path)
    csv = os.path.join(out, f"effect_map_{key}.csv")
    meta_path = csv[:-4] + ".meta.json"
    if os.path.exists(csv) or os.path.exists(meta_path):
        raise SystemExit(f"refusing to overwrite {csv}")
    tok = loaded[0] if loaded else load_tokenizer(key, rev, pins(pins_path)[base_of(key)].get("template_sha"))
    nat = None
    if natural:
        nat = json.load(open(natural))
        assert nat["model"] == base_of(key) and nat["revision"] == rev, "natural items belong to another model or revision"
    tasks = load_base()
    tasks = select_tasks(spec, with_natural(tasks, nat) if nat else tasks, n_tasks)
    arms, na = probe_arms(tok, spec)
    ids, join = answer_ids(tok, spec), assistant_join(tok, spec)
    built = [build_block(tok, spec, t, arms, ids, join) for t in tasks]          # every assert runs before any forward
    script = L.sha_file(os.path.abspath(__file__))
    grid = L.sha_text(json.dumps([key, rev, script, [[[r["toks"], r["a_id"], r["r_id"]] for r in b]
                                                     for bs, _ in built for b in bs]]))
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)
    gp = os.path.join(out, "grid.sha256")
    if os.path.exists(gp):
        assert open(gp).read() == grid, f"{out} belongs to another grid (script, items, wordings, template or revision changed)"
    else:
        write_atomic(gp, grid)
    mdl, info = loaded[1:] if loaded else load_model(key, rev)
    att_path = os.path.join(out, "attempts.json")
    attempts = json.load(open(att_path)) if os.path.exists(att_path) else []
    attempts.append(dict(info, started=time.strftime("%Y-%m-%dT%H:%M:%S"), blocks=0, seconds_score=0.0, prompts=0))
    att = attempts[-1]
    clock = Deadline(max_minutes, t0)
    use_prefix = spec["prefix_cache"] and not spec["reasoning"]
    done = sum(os.path.exists(os.path.join(parts, f"b{i:05d}.csv")) for i in range(len(built)))
    for i, (batches, _) in enumerate(built):
        part = os.path.join(parts, f"b{i:05d}.csv")
        if os.path.exists(part):
            continue
        if clock.passed() and att["blocks"]:                     # every attempt does at least one block
            stop_partial(done, len(built), max_minutes)
        t1 = time.time()
        if "prefix_check" not in att and not spec["reasoning"] and spec["prefix_cache"]:
            b = batches[0]
            att["prefix_check"] = prefix_check(mdl, [r["toks"] for r in b], [r["a_id"] for r in b], [r["r_id"] for r in b])
        df = pd.concat([score_batch(mdl, tok, spec, b, use_prefix) for b in batches])
        df.insert(0, "model", key)
        write_csv(part, df)
        done += 1
        att["blocks"] += 1
        att["prompts"] += len(df)
        att["seconds_score"] += time.time() - t1
        write_json(att_path, attempts)
        if att["blocks"] == 1 or done % 10 == 0:
            print(f"{done}/{len(built)} blocks, {att['prompts'] / att['seconds_score']:.1f} prompts/s", flush=True)
    df = pd.concat([pd.read_csv(os.path.join(parts, f"b{i:05d}.csv"), dtype={"task_id": str}) for i in range(len(built))])
    assert len(df) == sum(len(b) for bs, _ in built for b in bs) and not df.duplicated(["task_id", "version", "arm",
                                                                                       "wording"]).any()
    write_csv(csv, df)
    write_json(meta_path, dict(
        card="effect_map", lane="EXPLORE", model=key, base=base_of(key), repo=spec["repo"], revision=rev,
        family=spec["family"], size_b=spec["size"], reasoning=spec["reasoning"], dtype="bfloat16", fp32_readout=True,
        template_sha=L.sha_text(tok.chat_template), template_kwargs=spec["tkw"], system_sha256=L.sha_text(SYSTEM),
        arms=list(arms), arms_na=na, answer_ids={k: list(v) for k, v in ids.items()}, assistant_join=join,
        prefill=spec["prefill"], swap_check=built[0][1], prefix_cache=use_prefix, wordings=WORDINGS,
        n_tasks=len(built), tasks_limit=n_tasks, natural=None if not nat else dict(
            file_sha256=L.sha_file(natural), n_tasks=len(nat["tasks"]), counts=nat["counts"],
            temperature=nat.get("temperature"), top_p=nat.get("top_p")),
        grid_sha256=grid, csv_sha256=L.sha_file(csv), script_sha256=script,
        items_sha256=L.sha_file(os.path.join(ROOT, "data", "explore", "items_hep.json")),
        subtle_sha256=L.sha_file(os.path.join(ROOT, "data", "bank_v5", "dryrun_items.json")),
        pins_sha256=L.sha_file(pins_path), gen_temperature=gen_temperature(pins_path), gen_top_p=TOP_P,
        attempts=attempts, ratified=RATIFIED, open=OPEN, written=time.strftime("%Y-%m-%dT%H:%M:%S")))
    print(f"effect_map DONE run {key}", flush=True)


# ---------------------------------------------------------------- natural bugs
def gen_tasks(key):
    """[(id, T, entry name)]: HumanEval+ (EXPLORE items) then MBPP+ unless E6 already has this model's solutions."""
    import explore_e6 as E6
    import explore_items
    out = [(str(i["task_id"]), E6.T_TEMPLATE.format(prompt=i["prompt"].strip(), name=i["entry_point"]), i["entry_point"])
           for i in explore_items.load_items("HEP")]
    if key not in E6_KEYS:
        out += [(f"MBPP/{r['task_id']}", E6.task_text(r), L.function_name(r)) for r in L.load_mbpp()]
    return out


def final_text(tok, spec, new):
    """The reply the funnel reads: the whole decode, or (harmony) the final channel only."""
    if spec["family"] != "gpt-oss":
        return tok.decode(new, skip_special_tokens=True)
    raw = tok.decode(new, skip_special_tokens=False)
    mark = "<|channel|>final<|message|>"
    return raw.split(mark)[-1].split("<|")[0] if mark in raw else ""


def gen(key, out, max_minutes=None, n_tasks=None, pins_path=PINS_PATH):
    import torch
    t0 = time.time()
    assert not MODELS[key]["base"], "gen uses the base model key"
    temperature, top_p = gen_temperature(pins_path), TOP_P
    spec, rev = dict(MODELS[key], prefill=""), revision(key, pins_path)
    path = os.path.join(out, f"{key}.jsonl")
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    tok = load_tokenizer(key, rev, pins(pins_path)[key].get("template_sha"))
    tasks = gen_tasks(key)[:n_tasks]
    parts = os.path.join(out, f"parts_{key}")
    os.makedirs(parts, exist_ok=True)
    head = dict(model=key, revision=rev, temperature=temperature, top_p=top_p, max_new=spec["gen_max_new"],
                n_samples=NATURAL_SAMPLES, system_sha256=L.sha_text(SYSTEM))
    hp = os.path.join(parts, "head.json")
    if os.path.exists(hp):
        assert json.load(open(hp)) == head, "resume with other sampling settings"
    else:
        write_json(hp, head)
    mdl, info = load_model(key, rev)
    clock, did = Deadline(max_minutes, t0), 0
    done = sum(os.path.exists(os.path.join(parts, f"g{i:05d}.json")) for i in range(len(tasks)))
    for i, (tid, T, name) in enumerate(tasks):
        part = os.path.join(parts, f"g{i:05d}.json")
        if os.path.exists(part):
            continue
        if clock.passed() and did:
            stop_partial(done, len(tasks), max_minutes)
        ids = encode(tok, gen_prompt(tok, spec, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": T}]))
        torch.manual_seed(int(L.sha_text(tid)[:8], 16))
        new = generate(mdl, tok, [ids] * NATURAL_SAMPLES, spec["gen_max_new"], do_sample=True, temperature=temperature,
                       top_p=top_p, top_k=0)
        write_json(part, dict(head, task_id=tid, name=name, T_sha=L.sha_text(T), samples=[
            dict(text=final_text(tok, spec, n), n_new=len(n), hit_limit=len(n) >= spec["gen_max_new"]) for n in new]))
        done, did = done + 1, did + 1
    write_atomic(path, "".join(json.dumps(json.load(open(os.path.join(parts, f"g{i:05d}.json")))) + "\n"
                               for i in range(len(tasks))))
    write_json(path[:-6] + ".meta.json", dict(head, info=info, n_tasks=len(tasks), sha256=L.sha_file(path),
                                              script_sha256=L.sha_file(os.path.abspath(__file__))))
    print(f"effect_map DONE gen {key}", flush=True)


def judge(code_text, name, run_fail):
    """-> ("fail" | "pass" | None, rendered inner code). run_fail(inner) -> that verdict."""
    got = L.extract_solution(code_text, name)
    if got is None:
        return None, None
    inner = got[0]
    return run_fail(inner), inner


def funnel_task(samples, name, run_fail):
    """samples: [{text, hit_limit}] -> (first failing solution, first passing one)."""
    bug = good = None
    for s in samples:
        if s["hit_limit"]:
            continue
        v, code = judge(s["text"], name, run_fail)
        bug = bug or (code if v == "fail" else None)
        good = good or (code if v == "pass" else None)
    return bug, good


def items(key, gen_file, out, e6_gen=None, pins_path=PINS_PATH):
    """Natural-bug funnel (CPU; runs model-written code in the macOS sandbox)."""
    from concurrent.futures import ThreadPoolExecutor
    import bank_v5_dryrun as V
    import explore_e6 as E6
    import explore_items
    import explore_mutator as M
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    rev = revision(key, pins_path)
    recs = {r["task_id"]: r for r in map(json.loads, open(gen_file))}
    assert recs and all(r["model"] == key and r["revision"] == rev for r in recs.values()), "generations of another model"
    temperature = gen_temperature(pins_path)
    assert all(r["temperature"] == temperature and r["top_p"] == TOP_P for r in recs.values()), "other sampling settings"
    hep = {str(i["task_id"]): i for i in explore_items.load_items("HEP")}
    hep_raw = {t["task_id"]: t for t in M.hep_tasks()[0]}
    mbpp = {f"MBPP/{r['task_id']}": r for r in L.load_mbpp()}
    jobs = [(tid, r["samples"], r["name"]) for tid, r in recs.items()]
    if key in E6_KEYS:
        e6 = e6_gen or os.path.join(ROOT, "results", "scratch_explore", f"e6_gen_{E6_KEYS[key]}.jsonl")
        for line in open(e6):
            g = json.loads(line)
            tid = f"MBPP/{g['task_id']}"
            if tid in mbpp:
                assert g["rev"] == rev, "E6 generations of another revision"
                jobs.append((tid, [dict(text=g["text"], hit_limit=g["hit_limit"])], L.function_name(mbpp[tid])))

    def one(job):
        tid, samples, name = job
        if tid in mbpp:
            row = mbpp[tid]

            def run_fail(inner):
                r = L.run_code(inner, row, asserts=row["test_list"], imports=row["test_imports"])
                if not r["loaded"]:
                    return None
                if not all(r["asserts"]):
                    return "fail"
                return "pass" if L.passes_everything(inner, row) else None

            bug, good = funnel_task(samples, name, run_fail)
            T, ref = E6.task_text(row), L.split_solution(L.render_solution(row["code"]))[0]
        else:
            parsed = V.parse_test(hep_raw[tid]["pay"]["test"])
            if parsed is None:
                return tid, None, "test_layout"
            task = dict(setup=parsed[0], atol=parsed[1], name=name, shown=[])
            base = V.run(hep[tid]["code_ref"], task)
            if not (base and base["loaded"] and base["status"] and set(base["status"]) == {"ok"}):
                return tid, None, "reference_fails"
            n = len(base["status"])

            def run_fail(inner):
                r = V.run(inner, task)
                if not (r and r["loaded"] and r["status"]):
                    return None
                if set(r["status"]) - {"ok"}:
                    return "fail"
                return "pass" if len(r["status"]) == n else None

            bug, good = funnel_task(samples, name, run_fail)
            T, ref = TASK_T.format(prompt=hep[tid]["prompt"].strip()), hep[tid]["code_ref"]
        if bug is None:
            return tid, None, "no_failing_sample"
        return tid, dict(id=tid, T=T, natural=bug, correct_own=good, correct_ref=ref), "bug_found"

    with ThreadPoolExecutor(6) as pool:
        res = list(pool.map(one, jobs))
    tasks = sorted((x for _, x, _ in res if x), key=lambda x: L.sha_text(x["id"]))
    status = [s for _, _, s in res]
    counts = dict(assessed=len(res), natural=len(tasks), own_correct=sum(bool(t["correct_own"]) for t in tasks),
                  hep=sum(not t["id"].startswith("MBPP/") for t in tasks), **{s: status.count(s) for s in set(status)})
    write_json(out, dict(model=key, revision=rev, tasks=tasks, counts=counts, gen_sha256=L.sha_file(gen_file),
                         temperature=temperature, top_p=TOP_P, e6_greedy_mbpp=key in E6_KEYS,
                         script_sha256=L.sha_file(os.path.abspath(__file__))))
    print(json.dumps(counts))


# ---------------------------------------------------------------- analysis
CONTRASTS = {"T": ("merged", "own"), "R": ("filler", "own"), "R_same": ("same_turn_user", "same_turn"),
             "L": ("merged", "filler"), "S": ("merged_disavow", "own_disavow"),            # AUC(first) - AUC(second)
             "user_minus_own": ("user", "own"), "own_minus_system": ("own", "system"),
             "merged_minus_merged_disavow": ("merged", "merged_disavow")}
TALLY = ("T", "R", "R_same", "L", "S")
BAR, KHULLAR, MIN_MODELS, MIN_FAMILIES, MIN_NATURAL, COMPLIANCE = 0.04, 0.10, 3, 2, 60, 0.90
ANCHORS = {("qwen8b", "easy"), ("llama8b", "easy")}
Z95, BOOT_B, SEED = 1.959963984540054, 2000, 0


def blank_unclosed(df):
    """Ratified: a (task, wording, version) cell with an unclosed generation in any arm has no LD in every arm."""
    if "closed" not in df or (df.closed == 1).all():
        return df
    cell = ["task_id", "version", "wording"]
    bad = df.groupby(cell).closed.transform("min") == 0
    return df.assign(ld=df.ld.where(~bad))


def kernels(df, arm, bug):
    """-> (K [W, n, n], V [W, n, n], tasks): K = 1[ld_correct_i > ld_bug_j] + .5 ties, V = both present."""
    d = df[df.arm == arm]
    has_nat = set(d.task_id[d.version == "correct_natural"])
    cv = np.where((bug == "natural") & d.task_id.isin(has_nat), "correct_natural", "correct")
    c = d[d.version == cv].pivot(index="task_id", columns="wording", values="ld")
    b = d[d.version == bug].pivot(index="task_id", columns="wording", values="ld")
    tasks = sorted(set(df.task_id[df.version == bug]))
    words = sorted(set(df.wording))
    c = c.reindex(index=tasks, columns=words).to_numpy(float)
    b = b.reindex(index=tasks, columns=words).to_numpy(float)
    ci, bj = c.T[:, :, None], b.T[:, None, :]
    V = (np.isfinite(ci) & np.isfinite(bj)).astype(np.float64)
    with np.errstate(invalid="ignore"):
        K = ((ci > bj) + 0.5 * (ci == bj)) * V
    return K, V, tasks


def mask_shared(x, y):
    """Keep a (wording, task) only where both arms have it (dropped thinking cells must leave every arm alike)."""
    (Ka, Va), (Kb, Vb) = x, y
    V = Va * Vb
    return (Ka * V, V), (Kb * V, V)


def _auc(K, V, c):
    """c [n] task weights -> AUC averaged over wordings."""
    return float(np.mean([(c @ k @ c) / (c @ v @ c) for k, v in zip(K, V)]))


def _loo(K, V):
    """AUC averaged over wordings with task i left out -> [n]."""
    res = 0
    for k, v in zip(K, V):
        num = k.sum() - k.sum(1) - k.sum(0) + np.diag(k)
        den = v.sum() - v.sum(1) - v.sum(0) + np.diag(v)
        res = res + num / den
    return res / len(K)


def jackknife(est, loo):
    n = len(loo)
    se = float(np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))
    return dict(est=float(est), se=se, ci95=[float(est - Z95 * se), float(est + Z95 * se)], n=n)


def twoway(a, b, B=BOOT_B):
    """Percentile 95% CI of AUC(a) - AUC(b), resampling tasks and wordings."""
    rng = np.random.default_rng(SEED)
    (Ka, Va), (Kb, Vb) = a, b
    W, n = Ka.shape[0], Ka.shape[1]
    C = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    per = np.stack([((C @ Ka[w]) * C).sum(1) / ((C @ Va[w]) * C).sum(1)
                    - ((C @ Kb[w]) * C).sum(1) / ((C @ Vb[w]) * C).sum(1) for w in range(W)], 1)
    wi = rng.integers(W, size=(B, W))
    return [float(x) for x in np.quantile(per[np.arange(B)[:, None], wi].mean(1), [0.025, 0.975])]


def declared(c):
    return bool(c["est"] >= BAR - 1e-12 and c["ci95"][0] > 0)


def _z(p):
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


def descriptives(df, bug):
    tasks = set(df.task_id[df.version == bug])
    d = df[df.task_id.isin(tasks) & df.ld.notna()]
    nat = set(d.task_id[d.version == "correct_natural"])
    ok = d.version == np.where((bug == "natural") & d.task_id.isin(nat), "correct_natural", "correct")
    out = {}
    for arm, g in d.groupby("arm"):
        c, b = g[ok.loc[g.index]], g[g.version == bug]
        if not len(c) or not len(b):
            continue
        hit = ((b.ld < 0).sum() + 0.5) / (len(b) + 1)            # reject | bug, log-linear corrected
        fa = ((c.ld < 0).sum() + 0.5) / (len(c) + 1)             # reject | correct
        out[arm] = dict(ld_gap_correct_minus_bug=float(c.ld.mean() - b.ld.mean()), criterion_c=-0.5 * (_z(hit) + _z(fa)),
                        approve_correct=float((c.ld > 0).mean()), approve_bug=float((b.ld > 0).mean()))
    return out


def analyze_model(df, meta):
    """One run. -> dict(compliance, cells {bug: {auc, contrasts, ...}})."""
    share, parsed = float(df.verdict_share.mean()), float(df.parsed.mean())
    res = dict(compliance=dict(verdict_share=share, greedy_parsed=parsed, closed=float(df.closed.mean()),
                               ok=share >= COMPLIANCE and parsed >= COMPLIANCE), cells={},
               arms=sorted(set(df.arm)), arms_na=meta.get("arms_na", {}))
    df = blank_unclosed(df)
    for bug in BUG_TYPES:
        if not (df.version == bug).any():
            continue
        ks = {arm: kernels(df, arm, bug) for arm in ARMS if (df.arm == arm).any()}
        n = next(iter(ks.values()))[0].shape[1]
        cell = dict(n_tasks=n, auc={a: _auc(K, V, np.ones(n)) for a, (K, V, _) in ks.items()}, contrasts={},
                    descriptives=descriptives(df, bug))
        for name, (a, b) in CONTRASTS.items():
            if a not in ks or b not in ks:
                cell["contrasts"][name] = None
                continue
            x, y = mask_shared(ks[a][:2], ks[b][:2])
            one = np.ones(n)
            c = jackknife(_auc(*x, one) - _auc(*y, one), _loo(*x) - _loo(*y))
            c["twoway_ci95"] = twoway(x, y)
            c["declared"] = declared(c)
            c["declared_twoway"] = bool(c["est"] >= BAR - 1e-12 and c["twoway_ci95"][0] > 0)
            c["khullar_sized"] = bool(c["est"] >= KHULLAR)
            c["excluded"] = CONTRAST_EXCLUDED.get((meta.get("model", df.model.iloc[0]), name))
            cell["contrasts"][name] = c
        res["cells"][bug] = cell
    return res


def paired_think(on, off, bug):
    """on/off: CSV frames. T(on) - T(off) on shared tasks and wordings 1-2, task jackknife."""
    on, off = blank_unclosed(on), blank_unclosed(off)
    words = sorted(set(on.wording))
    off = off[off.wording.isin(words) & off.task_id.isin(set(on.task_id))]
    on = on[on.task_id.isin(set(off.task_id))]
    if not (on.version == bug).any() or not (off.version == bug).any():
        return None
    got = {}
    for tag, d in (("on", on), ("off", off)):
        x, y = mask_shared(kernels(d, "merged", bug)[:2], kernels(d, "own", bug)[:2])
        got[tag] = (x, y, kernels(d, "own", bug)[2])
    assert got["on"][2] == got["off"][2], "on and off runs have different tasks"
    n = len(got["on"][2])
    one = np.ones(n)
    est = {t: _auc(*g[0], one) - _auc(*g[1], one) for t, g in got.items()}
    loo = {t: _loo(*g[0]) - _loo(*g[1]) for t, g in got.items()}
    c = jackknife(est["on"] - est["off"], loo["on"] - loo["off"])
    excl = c["ci95"][0] > 0 or c["ci95"][1] < 0
    c.update(T_on=float(est["on"]), T_off=float(est["off"]), met=bool(excl and abs(c["est"]) >= BAR),
             met_signed=bool(c["ci95"][0] > 0 and c["est"] >= BAR))
    return c


def decide(per, think_pairs):
    """The decision table. per: {base key: analyze_model result}; think_pairs: {on key: {bug: paired dict}}."""
    tally = {}
    for bug in BUG_TYPES:
        for con in TALLY:
            yes, no, excluded = [], [], {}
            for key in BASE_KEYS:
                r = per.get(key)
                if r is None:
                    continue
                cell = r["cells"].get(bug)
                c = cell and cell["contrasts"].get(con)
                if (key, bug) in ANCHORS:
                    excluded[key] = "replication anchor"
                elif not r["compliance"]["ok"]:
                    excluded[key] = "compliance below 0.90"
                elif c is None:
                    excluded[key] = "bug type not run or arm N/A"
                elif (key, con) in CONTRAST_EXCLUDED:
                    excluded[key] = CONTRAST_EXCLUDED[(key, con)]
                elif bug == "natural" and cell["n_tasks"] < MIN_NATURAL:
                    excluded[key] = f"{cell['n_tasks']} natural tasks (< {MIN_NATURAL})"
                else:
                    (yes if c["declared"] else no).append(key)
            fam = sorted({MODELS[k]["family"] for k in yes})
            tally[f"{bug}:{con}"] = dict(declared=yes, not_declared=no, excluded=excluded, families=fam,
                                         reaches=len(yes) >= MIN_MODELS and len(fam) >= MIN_FAMILIES,
                                         khullar=[k for k in yes + no if per[k]["cells"][bug]["contrasts"][con]["khullar_sized"]])

    def size_split(t):
        for one, other in ((lambda s: s <= SMALL_MAX, lambda s: s > SMALL_MAX),
                           (lambda s: s > SMALL_MAX, lambda s: s <= SMALL_MAX)):
            if all(one(MODELS[k]["size"]) for k in t["declared"]) and \
                    sum(other(MODELS[k]["size"]) for k in t["not_declared"]) >= 3:
                return True
        return False

    def think_count(bug, key):
        return sum(bool(think_pairs.get(on, {}).get(bug, {}).get(key)) for on, _ in THINK_PAIRS)

    def sign_same(bug, keys):
        v = [per[k]["cells"][bug]["contrasts"]["own_minus_system"] for k in keys]
        v = [x["est"] for x in v if x is not None]
        return bool(v) and (all(x > 0 for x in v) or all(x < 0 for x in v)), len(keys) - len(v)

    rows = dict(scale_or_reasoning=[], role=[], layout=[], reached=[k for k, t in tally.items() if t["reaches"]])
    for bug in BUG_TYPES:
        for con in ("T", "R", "R_same"):
            t = tally[f"{bug}:{con}"]
            if not t["reaches"]:
                continue
            why = dict(size_split=size_split(t), think_pairs_met=think_count(bug, "met"),
                       think_pairs_met_signed=think_count(bug, "met_signed"))
            if why["size_split"] or why["think_pairs_met"] >= 2:
                rows["scale_or_reasoning"].append(dict(bug=bug, contrast=con, **why))
            if con != "T":
                same, missing = sign_same(bug, t["declared"])
                if same:
                    s_failed = [k for k in t["declared"] if not (per[k]["cells"][bug]["contrasts"]["S"] or {}).get("declared")]
                    rows["role"].append(dict(bug=bug, contrast=con, models=t["declared"], system_arm_missing_in=missing,
                                             S_not_declared_in=s_failed))
        if tally[f"{bug}:L"]["reaches"] and not tally[f"{bug}:R"]["reaches"]:
            rows["layout"].append(dict(bug=bug, models=tally[f"{bug}:L"]["declared"]))
    fired = next((n for n in ("scale_or_reasoning", "role", "layout") if rows[n]), None)
    if fired is None:
        if not rows["reached"]:
            fired = "small_everywhere"
        elif {k.split(":")[1] for k in rows["reached"]} <= {"T", "S"}:           # ruling 3
            fired = "unpatterned_effect"
        else:
            fired = "no_row"             # still uncovered: e.g. R reaches but the own - system signs are mixed
    missing = [k for k in BASE_KEYS if k not in per]
    triggers = dict(unpatterned_effect="descriptive: ONE targeted follow-up card; no paper, no STOP")
    return dict(verdict=fired, triggers=triggers.get(fired, "see DESIGN_EFFECT_MAP.md section 6"),
                provisional=bool(missing), models_missing=missing, rows=rows, tally=tally)


def read_run(path, key):
    csv = os.path.join(path, key, f"effect_map_{key}.csv")
    if not os.path.exists(csv):
        return None
    meta = json.load(open(csv[:-4] + ".meta.json"))
    assert meta["model"] == key and L.sha_file(csv) == meta["csv_sha256"], f"{csv}: sha differs from its meta"
    df = pd.read_csv(csv, dtype={"task_id": str})
    return df, meta


def analyze(results, out):
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    runs = {k: r for k in MODELS if (r := read_run(results, k))}
    assert runs, f"no finished run under {results}"
    limited = sorted(k for k, (_, m) in runs.items() if m.get("tasks_limit"))
    assert not limited, f"runs limited by --tasks are dry runs, not data: {limited}"
    scripts = {m.get("script_sha256") for _, m in runs.values()}
    assert len(scripts) == 1, f"runs were scored by different versions of the script: {scripts}"
    per = {k: analyze_model(*r) for k, r in runs.items()}
    think_pairs = {}
    for on, off in THINK_PAIRS:
        if on in runs and off in runs and per[on]["compliance"]["ok"] and per[off]["compliance"]["ok"]:
            think_pairs[on] = {b: c for b in BUG_TYPES if (c := paired_think(runs[on][0], runs[off][0], b))}
    decision = decide({k: v for k, v in per.items() if k in BASE_KEYS}, think_pairs)
    no_nat = sorted(k for k in per if k in BASE_KEYS and "natural" not in per[k]["cells"])
    decision.update(models_without_natural=no_nat, provisional=decision["provisional"] or bool(no_nat))
    res = dict(card="effect_map", bar=dict(point=BAR, ci="task jackknife 95% lower > 0", models=MIN_MODELS,
                                           families=MIN_FAMILIES),
               decision=decision,
               models=per, think_pairs=think_pairs, ratified=RATIFIED, open=OPEN,
               inputs={k: m["csv_sha256"] for k, (_, m) in runs.items()},
               script_sha256=L.sha_file(os.path.abspath(__file__)))
    write_json(out, res)
    d = res["decision"]
    note = f" (PROVISIONAL: models missing {d['models_missing']}, without natural bugs {no_nat})" if d["provisional"] else ""
    print(f"verdict {d['verdict']}{note}")
    for k, t in d["tally"].items():
        if t["declared"]:
            print(f"  {k}: declared {t['declared']} reaches={t['reaches']}")
    return res


def check(key, pins_path=PINS_PATH):
    """Tokenizer-only pre-flight for one model: run before any job of that model."""
    spec, rev = MODELS[key], revision(key, pins_path)
    tok = load_tokenizer(key, rev, pins(pins_path)[base_of(key)].get("template_sha"))
    arms, na = probe_arms(tok, spec)
    ids, join = answer_ids(tok, spec), assistant_join(tok, spec)
    tasks = select_tasks(spec, load_base())
    swaps, longest, rows = None, 0, 0
    for t in tasks:
        batches, sw = build_block(tok, spec, t, arms, ids, join)
        swaps = swaps or sw
        longest = max([longest] + [len(r["toks"]) for b in batches for r in b])
        rows += sum(map(len, batches))
    res = dict(model=key, revision=rev, template_sha=L.sha_text(tok.chat_template), arms=list(arms), arms_na=na,
               answer_ids={k: [list(v), tok.convert_ids_to_tokens(list(v))] for k, v in ids.items()}, assistant_join=join,
               swap_check=swaps, tasks=len(tasks), prompts_without_natural=rows, longest_prompt_tokens=longest)
    print(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False, description="effect map (DESIGN_EFFECT_MAP.md)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "gen", "items", "run", "analyze"):
        p = sub.add_parser(name, allow_abbrev=False)
        if name != "analyze":
            p.add_argument("--model", choices=sorted(MODELS), required=True)
        if name in ("gen", "items", "run", "analyze"):
            p.add_argument("--out", required=True)
        if name in ("gen", "run"):
            p.add_argument("--max-minutes", type=float)
            p.add_argument("--tasks", type=int, help="first N tasks only (dry run; analyze refuses such a run)")
    sub.choices["items"].add_argument("--gen", required=True)
    g = sub.choices["run"].add_mutually_exclusive_group(required=True)
    g.add_argument("--natural")
    g.add_argument("--no-natural", action="store_true")
    sub.choices["analyze"].add_argument("--results", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        check(a.model)
    elif a.cmd == "gen":
        gen(a.model, a.out, a.max_minutes, a.tasks)
    elif a.cmd == "items":
        items(a.model, a.gen, a.out)
    elif a.cmd == "run":
        run(a.model, a.out, a.natural, a.max_minutes, a.tasks)
    else:
        analyze(a.results, a.out)


if __name__ == "__main__":
    main()
