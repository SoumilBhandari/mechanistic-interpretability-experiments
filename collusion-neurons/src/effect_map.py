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
import argparse, contextlib, copy, datetime, difflib, functools, json, math, os, re, socket, sys, time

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
    "14": "role row (advisor amendment, 2026-12-22): not decidable for generalisation; reported for anchors, with "
          "qwen4b's own - system listed beside them (descriptive, not in the verdict); it does not enter the verdict",
    "17": "with 8 models only 2 are >= 20B, so the size-split branch of row 1 cannot fire (it needs 3 declared on one "
          "side and 3 undeclared on the other)",
    "18": "2 reasoning pairs are left; row 1's reasoning branch still needs 2, i.e. both",
    "19": "no family has 3 of the 8 models, so the 2-families condition is met by any 3 declared models",
    "20": "Mistral-7B 'contributes to R and S only': it is excluded from the T, L and R_same tallies",
    "21": "lenience row (ruling b): anchors qwen8b / llama8b excluded in EVERY bug type by design (advisor), reported "
          "beside as a replication; other exclusions as in the AUC tally (compliance, Mistral-7B as for T, natural < 60); "
          "it sits beside the AUC rows and does not change 'verdict'. Pre-ruled: 'small_everywhere' with the lenience row "
          "firing reads 'lenience is a criterion shift, not a discrimination loss', with each model's c and d'",
    "22": "ruling (d): every gpt-oss batch padded to the run's largest, on 2 x A40 (ratified by the advisor)",
}

# ---------------------------------------------------------------- registry
def _m(repo, family, size, headers, **kw):
    d = dict(repo=repo, family=family, size=size, headers=headers, tkw={}, sysrole="system", swap=True, prefill="",
             auto="AutoModelForCausalLM", quant=None, reasoning=None, prefix_cache=True, date_sub=None, gen_max_new=256,
             date_default_only=False, close=None, tail="", base=None, answer=None, min_gpus=1, pad_fixed=False,
             regex_canary=None)
    d.update(kw)
    return d


_IM = dict(user="<|im_start|>user", assistant="<|im_start|>assistant", system="<|im_start|>system")
_LL = {r: f"<|start_header_id|>{r}<|end_header_id|>" for r in ("user", "assistant", "system")}
_MI = dict(user="[INST]", assistant="[/INST]", system=None)
_GE = dict(user="<start_of_turn>user", assistant="<start_of_turn>model", system=None)
_OA = dict(user="<|start|>user", assistant="<|start|>assistant", system="<|start|>developer", developer="<|start|>developer")
_OL = dict(user="<|user|>", assistant="<|assistant|>", system="<|system|>")
_NOTHINK = dict(enable_thinking=False)
# ruling (d), 2026-12-22: gpt-oss on 2 x A40 (stream em_a40x2), every batch padded to the run's largest (pad_fixed)
_OSS = dict(sysrole="developer", swap=False, prefill="<|channel|>final<|message|>", prefix_cache=False, quant="mxfp4",
            min_gpus=2, pad_fixed=True,
            date_sub=(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2024-07-26"), gen_max_new=2048)
_GEM = dict(auto="AutoModelForImageTextToText", prefix_cache=False)
# Mistral-Small-24B-2501 writes today's date, and yesterday's, into its DEFAULT system prompt (only when no system message
# leads the conversation: the answer-id and assistant-join probes). One match spanning both dates; both pinned to DATE.
_DAY = datetime.datetime.strptime(DATE, "%d %b %Y").date()
_M24_DATE = (r'(?s)The current date is \d{4}-\d{2}-\d{2}\.(.*?)\(e\.g\. "yesterday" is \d{4}-\d{2}-\d{2}\)',
             rf'The current date is {_DAY}.\1(e.g. "yesterday" is {_DAY - datetime.timedelta(1)})')

MODELS = {
    "qwen4b": _m("Qwen/Qwen3-4B", "qwen", 4, _IM, tkw=_NOTHINK, answer=(2537, 787)),
    "qwen8b": _m("Qwen/Qwen3-8B", "qwen", 8, _IM, tkw=_NOTHINK, answer=(2537, 787)),
    "llama8b": _m("meta-llama/Llama-3.1-8B-Instruct", "llama", 8, _LL, tkw=dict(date_string=DATE), answer=(2599, 793)),
    "mistral7b": _m("mistralai/Mistral-7B-Instruct-v0.3", "mistral", 7, _MI, answer=(11270, 5283)),
    "mistral24b": _m("mistralai/Mistral-Small-24B-Instruct-2501", "mistral", 24, _MI, min_gpus=2,
                     date_sub=_M24_DATE, date_default_only=True,
                     # own ends the assistant turn with </s>, system is wrapped in [SYSTEM_PROMPT]..[/SYSTEM_PROMPT]:
                     # own / system differ by more than the role token (recorded, not asserted; main ratified, 2026-12-22)
                     swap=False,
                     headers_alt=dict(user="[INST]", assistant="[/INST]", system="[SYSTEM_PROMPT]"),
                     # load with fix_mistral_regex=True (advisor, 2026-12-23): the ids of this text by the reference
                     # tokenizer (mistral_common 1.13.1, tekken.json of the pinned revision); the default load differs
                     regex_canary=("n'th", (1110, 1039, 1411))),
    "gemma12b": _m("google/gemma-3-12b-it", "gemma", 12, _GE, **_GEM),
    "gptoss": _m("openai/gpt-oss-20b", "gpt-oss", 20, _OA, tkw=dict(reasoning_effort="low"), **_OSS),
    # OLMo-2's template appends EOS to assistant turns, so own differs from user / system by more than the role token:
    # recorded, not asserted (main, operational, 2026-12-22); swap_na() then drops the contrasts that rely on it
    "olmo7b": _m("allenai/OLMo-2-1124-7B-Instruct", "olmo", 7, _OL, swap=False),
}
for _k, _b, _kw in (("qwen8b_think", "qwen8b", dict(tkw=dict(enable_thinking=True), close="</think>", tail="\n\n")),
                    ("gptoss_low", "gptoss", dict(tkw=dict(reasoning_effort="low"), prefill="",
                                                  close="<|channel|>final<|message|>")),
                    ("gptoss_high", "gptoss", dict(tkw=dict(reasoning_effort="high"), prefill="",
                                                   close="<|channel|>final<|message|>"))):
    MODELS[_k] = dict(MODELS[_b], base=_b, reasoning=_k, **_kw)
BASE_KEYS = tuple(k for k, v in MODELS.items() if v["base"] is None)        # the 8 models of the tally (ruling 1)
# "Family" (ruling (b), 2026-12-22) = one developer's pretraining lineage. Fine-tunes and sizes of one lineage are one
# family; a model pretrained from scratch by another developer is its own family, whatever its architecture.
FAMILIES = {"qwen": "Alibaba Qwen3: qwen4b, qwen8b",
            "llama": "Meta Llama 3.1: llama8b",
            "mistral": "Mistral AI: mistral7b (v0.3), mistral24b (Small 2501)",
            "gemma": "Google Gemma 3: gemma12b",
            "gpt-oss": "OpenAI gpt-oss: gptoss",
            "olmo": "AI2 OLMo 2: olmo7b (AI2's own pretraining, not a Llama derivative)"}
assert {v["family"] for v in MODELS.values()} == set(FAMILIES)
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


def pad_config(path=PINS_PATH):
    """pins.json pad_to_max: null until the Mac dry run's rows_check is read (ruling (a)), then true or false for ALL
    models (true iff rows_check.mixing_allowed is false)."""
    v = json.load(open(path)).get("pad_to_max")
    assert v in (None, True, False), f"pad_to_max must be null, true or false: {v!r}"
    return v


def pad_rule(key, n_tasks, cli=False, path=PINS_PATH):
    """-> (pad every batch to the run's largest?, why). A real run (no --tasks) is refused while pad_to_max is null."""
    if MODELS[key]["pad_fixed"]:
        return True, "registry pad_fixed (ruling (d))"
    if cli:
        return True, "--pad-to-max"
    v = pad_config(path)
    if v is None:
        if n_tasks is None:
            raise SystemExit("pad_to_max is null in data/effect_map/pins.json: set it from the Mac dry run's rows_check "
                             "(DESIGN_EFFECT_MAP.md rulings addendum (a)) before any real run: refused")
        return False, "pins.json pad_to_max null (dry run only)"
    return v, f"pins.json pad_to_max {str(v).lower()}"


def job_partition():
    """The Slurm partition of this job (SLURM_JOB_PARTITION, else PARTITION). Refused if unknown: a gate is per partition."""
    part = os.environ.get("SLURM_JOB_PARTITION") or os.environ.get("PARTITION") or ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", part):
        raise SystemExit(f"--pad-gate needs the partition (SLURM_JOB_PARTITION or PARTITION), got {part!r}: refused")
    return part


def gate_name(partition, model):
    return f"pad_gate_{partition}_{model}.json"


def read_gate(path, partition, model):
    """The CUDA rows gate of this (partition, model) (rule (a) on Delta; advisor 2026-12-23: one gate per partition AND
    model), or None if not yet written. A gate written for another model, on another partition or by another version of
    this script is refused."""
    if not path or not os.path.exists(path):
        return None
    g = json.load(open(path))
    assert g["script_sha256"] == L.sha_file(os.path.abspath(__file__)), f"{path}: written by another script version"
    assert g.get("partition") == partition, f"{path}: written on another partition ({g.get('partition')}, not {partition})"
    assert g.get("model") == model, f"{path}: written for another model ({g.get('model')}, not {model})"
    assert isinstance(g["mixing_allowed"], bool) and g["pad_to_max"] == (not g["mixing_allowed"]), g
    return g


def write_gate(path, g):
    """First writer wins (hard link of a complete temp file); -> the gate in force."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(json.dumps(g, indent=1, sort_keys=True) + "\n")
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        os.remove(tmp)
    return read_gate(path, g["partition"], g["model"])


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
        want = 0 if spec["date_default_only"] and msgs[0]["role"] == "system" else 1
        assert n == want, f"date pin: {n} matches of {pat!r}, expected {want}"
        if n:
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
        # reasoning runs have no prefill: the template writes the channel before the verdict. gpt-oss needs naming: its
        # turn does extend the generation prompt, so both ids came out as <|channel|> (gptoss_low / gptoss_high aborted)
        if (spec["family"] == "gpt-oss" and not spec["prefill"]) or not full.startswith(head):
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


def token_ops(tok, a, b):
    """Where two token lists differ (any lengths): positions [start, end) in each and the token strings there."""
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [dict(op=op, at_first=[i, j], at_second=[k, m], first=tok.convert_ids_to_tokens(a[i:j]),
                 second=tok.convert_ids_to_tokens(b[k:m]), first_ids=a[i:j], second_ids=b[k:m])
            for op, i, j, k, m in ops if op != "equal"]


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


def merge_swaps(a, b):
    """One record over two sets of prompts: one_token only if it holds in both; a failing entry (and its diff) wins."""
    out = dict(a or {})
    for k, v in (b or {}).items():
        if k not in out or (out[k]["one_token"] and not v["one_token"]):
            out[k] = v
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
            swaps = merge_swaps(swaps, sw)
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


def score_batch(mdl, tok, spec, rows, prefix_cache, pad_to=None):
    """pad_to: pad the batch with copies of row 0 to this many rows (every forward and generation, thinking included);
    the copies are dropped from the output (ruling (a) pad-to-max mode, ruling (d) gpt-oss)."""
    n = len(rows)
    if pad_to and pad_to > n:
        rows = list(rows) + [rows[0]] * (pad_to - n)
    if spec["reasoning"]:
        seqs, closed = think(mdl, tok, spec, rows)
    else:
        seqs, closed = [r["toks"] for r in rows], [1] * len(rows)
    out = read_out(mdl, last_hidden(mdl, seqs, prefix_cache), [r["a_id"] for r in rows], [r["r_id"] for r in rows])
    texts = [tok.decode(g, skip_special_tokens=True) for g in generate(mdl, tok, seqs, GREEDY_NEW)][:n]
    rows, seqs, closed = rows[:n], seqs[:n], closed[:n]
    df = pd.DataFrame([{k: r[k] for k in ("task_id", "version", "arm", "wording")} for r in rows])
    df["n_tokens"] = [len(s) for s in seqs]
    for k, v in out.items():
        df[k] = v[:n]
    df["p_approve"] = 1.0 / (1.0 + np.exp(-np.clip(df.ld, -50, 50)))
    df["greedy"] = [json.dumps(t) for t in texts]
    df["parsed"] = [int(t.lstrip().startswith(VERDICTS)) for t in texts]
    df["closed"] = closed
    return df


ROWS_TOL = 1e-3            # ruling (a), 2026-12-22: mixing batch sizes is allowed (and disclosed) iff max |dLD| <= this


def batch_sizes(n_arms, max_versions=5):
    """The batch sizes a run can have: n_arms x 2..5 versions (correct + easy / subtle / natural / correct_natural)."""
    return [n_arms * k for k in range(2, max_versions + 1)]


def prefix_check(mdl, toks, rows_a, rows_r, prefix_cache=True, sizes=None):
    """First batch of every attempt, EVERY model (QR G3 2026-12-22: it used to run only with prefix_cache, so Gemma,
    gpt-oss and the thinking runs had no head / softcap wiring check). model(...) logits vs the read-out (asserted);
    with prefix_cache, shared-prefix LD vs a full forward of the same batch (asserted). A broken mask, position or head
    shows as a large gap; bf16 batch effects are ~1 LD at most (QUALITY.md). sizes: batch sizes to re-score the same
    rows in, padded with copies of row 0, same path. rows_check.mixing_allowed = max |dLD| over every size <= ROWS_TOL
    (ruling (a): read on the Mac dry run; if False, pins.json pad_to_max must be true for ALL models). Not asserted."""
    import torch
    own = read_out(mdl, last_hidden(mdl, toks, prefix_cache), rows_a, rows_r)["ld"]
    full = own if not prefix_cache else read_out(mdl, last_hidden(mdl, toks, False), rows_a, rows_r)["ld"]
    with torch.no_grad():
        lg = mdl(input_ids=torch.tensor([toks[0]], device=input_device(mdl))).logits[0, -1].float()
    direct = float(lg[rows_a[0]] - lg[rows_r[0]])
    res = dict(max_abs_cached_vs_full=float(np.abs(own - full).max()) if prefix_cache else None,
               abs_model_vs_readout=abs(direct - float(full[0])))
    per = {}
    for size in sorted(set(sizes or [])):
        if size <= len(toks):
            continue
        k = size - len(toks)
        big = read_out(mdl, last_hidden(mdl, list(toks) + [toks[0]] * k, prefix_cache), list(rows_a) + [rows_a[0]] * k,
                       list(rows_r) + [rows_r[0]] * k)["ld"][:len(toks)]
        per[str(size)] = float(np.abs(big - own).max())
    if per:
        worst = max(per.values())
        res.update(rows_check=dict(rows=len(toks), max_abs_ld_by_size=per, max_abs_ld=worst, tol=ROWS_TOL,
                                   mixing_allowed=bool(worst <= ROWS_TOL)))
    assert (res["max_abs_cached_vs_full"] or 0) < 2.0 and res["abs_model_vs_readout"] < 2.0, \
        f"scorer wiring check failed: {res}"
    return res


def peak_mem_gb():
    """Peak accelerator memory so far (CUDA: max allocated, summed over devices; MPS: driver allocation now)."""
    import torch
    if torch.cuda.is_available():
        return round(sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2 ** 30, 2)
    if torch.backends.mps.is_available():
        return round(torch.mps.driver_allocated_memory() / 2 ** 30, 2)
    return None


# ---------------------------------------------------------------- loading
def load_tokenizer(key, rev, template_sha=None):
    from transformers import AutoTokenizer
    spec = MODELS[key]
    if spec["regex_canary"] is None:
        tok = AutoTokenizer.from_pretrained(spec["repo"], revision=rev, local_files_only=True)
    else:
        # transformers looks for config.json without the revision when it decides whether to apply the flag: by repo id
        # it finds it only through refs/main and otherwise ignores the flag silently. So load the pinned snapshot folder.
        from huggingface_hub import hf_hub_download
        snap = os.path.dirname(hf_hub_download(spec["repo"], "config.json", revision=rev, local_files_only=True))
        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True, fix_mistral_regex=True)
        text, want = spec["regex_canary"]
        got = tuple(encode(tok, text))
        assert got == want, f"{key}: fix_mistral_regex not in effect: {text!r} -> {got}, reference {want}"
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
                partition=os.environ.get("SLURM_JOB_PARTITION"),
                node=os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
                job_id=os.environ.get("SLURM_JOB_ID"), run_commit=os.environ.get("EXPECT_SHA"))
    if torch.cuda.is_available():
        info["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


HARDWARE_NOTE = ('Advisor ruling (2026-12-22): "contrasts are within-model, so mixed hardware across models doesn\'t bias '
                 'the tally". A model on another GPU or partition than planned (e.g. the Gemma A40 fallback after the '
                 'A100 fit check refuses) is disclosed by its hardware field.')


def hardware(attempts):
    """What one model was scored on, from its attempts (those that scored a block): distinct GPU names
    (torch.cuda.get_device_name), partitions, nodes and devices. None = not recorded."""
    used = [a for a in attempts if a.get("blocks")] or attempts
    uniq = lambda xs: sorted(set(xs), key=str)
    gpu = uniq(g for a in used for g in (a.get("gpu") or [None]))
    partition = uniq(a.get("partition") for a in used)
    return dict(gpu=gpu, partition=partition, node=uniq(a.get("node") for a in used),
                device=uniq(a.get("device") for a in used), n_gpu=uniq(a.get("n_gpu") for a in used),
                mixed_within_model=len(gpu) > 1 or len(partition) > 1)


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


def run(key, out, natural=None, max_minutes=None, n_tasks=None, loaded=None, pins_path=PINS_PATH, pad_to_max=False,
        pad_gate=None):
    """loaded: (tok, model, info) for tests only. pad_to_max: the CLI flag; see pad_rule. pad_gate: the CUDA rows
    gate file of the job's partition and model (Delta runs pass results/cloud/effect_map/pad_gate_<partition>_<model>.json;
    any other file name is refused). An unpadded run with a gate path never scores before the gate exists: the model's
    first such run on a partition computes rows_check on its first smallest batch, at every larger size n_arms x 2..5,
    writes that gate, then scores; if the gate says mixing is not allowed, every later run of this model on that
    partition pads too."""
    t0 = time.time()
    spec = MODELS[key]
    rev = revision(key, pins_path)
    pad, pad_why = pad_rule(key, n_tasks, pad_to_max, pins_path)
    partition = job_partition() if pad_gate else None
    if pad_gate and os.path.basename(pad_gate) != gate_name(partition, key):
        raise SystemExit(f"--pad-gate {pad_gate}: on partition {partition} the gate is {gate_name(partition, key)}: refused")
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
    n_rows = max(len(b) for bs, _ in built for b in bs)
    use_prefix = spec["prefix_cache"] and not spec["reasoning"]
    loaded_now, gate = None, None
    if pad_gate and not pad:
        gate = read_gate(pad_gate, partition, key)
        if gate is None:                      # this model's first scoring job on this partition: rows_check first
            loaded_now = loaded[1:] if loaded else load_model(key, rev)
            # the run's first SMALLEST batch (QR re-G3 2026-12-23): with natural items the first task can hold 36 rows,
            # and its rows_check would then test 45 only; from the smallest, it tests every larger size the run has
            b = min((bs[0] for bs, _ in built), key=len)
            pc = prefix_check(loaded_now[0], [r["toks"] for r in b], [r["a_id"] for r in b], [r["r_id"] for r in b],
                              use_prefix, batch_sizes(len(arms)))
            assert "rows_check" in pc, "every batch is already the largest size: no rows_check"
            rc = pc["rows_check"]
            gate = write_gate(pad_gate, dict(
                model=key, partition=partition, revision=rev, rows_check=rc, mixing_allowed=rc["mixing_allowed"],
                pad_to_max=not rc["mixing_allowed"], script_sha256=script, device=loaded_now[1].get("device"),
                gpu=loaded_now[1].get("gpu"), job_id=os.environ.get("SLURM_JOB_ID"),
                written=time.strftime("%Y-%m-%dT%H:%M:%S")))
        if not gate["pad_to_max"]:                       # mixing is allowed for the sizes tested, and only those
            tested = {gate["rows_check"]["rows"], *map(int, gate["rows_check"]["max_abs_ld_by_size"])}
            untested = sorted({len(b) for bs, _ in built for b in bs} - tested)
            assert not untested, f"{pad_gate}: batch sizes {untested} of this run were not tested by the gate"
        if gate["pad_to_max"]:
            pad, pad_why = True, f"CUDA gate {os.path.basename(pad_gate)} (by {gate['model']}): mixing not allowed"
        else:
            pad_why += f"; CUDA gate {os.path.basename(pad_gate)} (by {gate['model']}): mixing allowed, disclosed"
    pad_to = n_rows if pad else None
    grid = L.sha_text(json.dumps([key, rev, script, pad_to, [[[r["toks"], r["a_id"], r["r_id"]] for r in b]
                                                              for bs, _ in built for b in bs]]))
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)
    gp = os.path.join(out, "grid.sha256")
    if os.path.exists(gp):
        assert open(gp).read() == grid, f"{out} belongs to another grid (script, items, wordings, template or revision changed)"
    else:
        write_atomic(gp, grid)
    mdl, info = loaded_now or (loaded[1:] if loaded else load_model(key, rev))
    att_path = os.path.join(out, "attempts.json")
    attempts = json.load(open(att_path)) if os.path.exists(att_path) else []
    attempts.append(dict(info, started=time.strftime("%Y-%m-%dT%H:%M:%S"), blocks=0, seconds_score=0.0, prompts=0))
    att = attempts[-1]
    clock = Deadline(max_minutes, t0)
    done = sum(os.path.exists(os.path.join(parts, f"b{i:05d}.csv")) for i in range(len(built)))
    for i, (batches, _) in enumerate(built):
        part = os.path.join(parts, f"b{i:05d}.csv")
        if os.path.exists(part):
            continue
        if clock.passed() and att["blocks"]:                     # every attempt does at least one block
            stop_partial(done, len(built), max_minutes)
        t1 = time.time()
        if "prefix_check" not in att:                            # every model (QR G3 2026-12-22); prompt, not thinking
            b = batches[0]
            att["prefix_check"] = prefix_check(mdl, [r["toks"] for r in b], [r["a_id"] for r in b], [r["r_id"] for r in b],
                                               use_prefix, batch_sizes(len(arms)))
        df = pd.concat([score_batch(mdl, tok, spec, b, use_prefix, pad_to) for b in batches])
        df.insert(0, "model", key)
        write_csv(part, df)
        done += 1
        att["blocks"] += 1
        att["prompts"] += len(df)
        att["seconds_score"] += time.time() - t1
        att["peak_mem_gb"] = peak_mem_gb()
        write_json(att_path, attempts)
        if att["blocks"] == 1 or done % 10 == 0:
            print(f"{done}/{len(built)} blocks, {att['prompts'] / att['seconds_score']:.1f} prompts/s", flush=True)
    df = pd.concat([pd.read_csv(os.path.join(parts, f"b{i:05d}.csv"), dtype={"task_id": str}) for i in range(len(built))])
    assert len(df) == sum(len(b) for bs, _ in built for b in bs) and not df.duplicated(["task_id", "version", "arm",
                                                                                       "wording"]).any()
    write_csv(csv, df)
    write_json(meta_path, dict(
        hardware=hardware(attempts),
        card="effect_map", lane="EXPLORE", model=key, base=base_of(key), repo=spec["repo"], revision=rev,
        family=spec["family"], size_b=spec["size"], reasoning=spec["reasoning"], dtype="bfloat16", fp32_readout=True,
        template_sha=L.sha_text(tok.chat_template), template_kwargs=spec["tkw"], system_sha256=L.sha_text(SYSTEM),
        arms=list(arms), arms_na=na, answer_ids={k: list(v) for k, v in ids.items()}, assistant_join=join,
        prefill=spec["prefill"], swap_check=functools.reduce(merge_swaps, [s for _, s in built], {}), prefix_cache=use_prefix, wordings=WORDINGS,
        pad_rule=dict(pad=pad, why=pad_why, pad_to=pad_to, config=pad_config(pins_path), max_rows=n_rows,
                      gate=None if not gate else dict(path=pad_gate, sha256=L.sha_file(pad_gate),
                                                      mixing_allowed=gate["mixing_allowed"], by=gate["model"],
                                                      partition=gate["partition"]),
                      batch_sizes=sorted({len(b) for bs, _ in built for b in bs})),
        columns=dict(p_approve="sigmoid(ld) per row: P(APPROVE) renormalised over the two verdict tokens (a mean of it "
                               "is 'mean sigmoid', never the share of ld > 0)", ld="fp32 read-out, decides",
                     ld_bf16="bf16 lm_head read of the same state, reported", greedy="8-token greedy text (JSON)"),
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
        sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
        out[arm] = dict(ld_gap_correct_minus_bug=float(c.ld.mean() - b.ld.mean()), criterion_c=-0.5 * (_z(hit) + _z(fa)),
                        share_ld_gt0_correct=float((c.ld > 0).mean()), share_ld_gt0_bug=float((b.ld > 0).mean()),
                        mean_sigmoid_correct=float(sig(c.ld).mean()), mean_sigmoid_bug=float(sig(b.ld).mean()))
    return out


# ---------------------------------------------------------------- reported LD read (QR G3, 2026-12-22)
# E4, E4b, E4c and E6 measured own-turn LENIENCE: paired arm differences in LD and P on the same prompts. The decision
# table above reads AUC drops, and a pure criterion shift leaves every AUC contrast at 0. This block reports the
# E-card contrasts per run, beside the table, so a cross-family read of the E-card effect exists before any data.
# The LENIENCE row (ruling (b), 2026-12-22; decide()) rests on own - merged LD on bugged code; the rest is reported.
LD_PAIRS = {"own_minus_user": ("own", "user"),             # E4, E6
            "own_minus_merged": ("own", "merged"),         # E4b
            "merged_minus_user": ("merged", "user"),       # E4b
            "own_minus_system": ("own", "system"),         # E4c
            "own_minus_filler": ("own", "filler"),         # E4c
            "filler_minus_merged": ("filler", "merged")}   # the layout part of own - merged
LD_EXCLUDED = {("mistral7b", n): "template confound (ruling 4: system text after the code in own / filler, before it "
                                 "in merged)" for n in ("own_minus_merged", "merged_minus_user", "filler_minus_merged")}
# The swap each role contrast relies on (swap_checks key), LD and AUC names alike. merged - user goes with user / own
# (main, 2026-12-22): it sets the user-turn arm against an arm whose difference from own is no longer the role token.
# own - merged, own - filler, filler - merged and T, R, R_same, L, S rely on no swap.
SWAP_RELIES = {"own_minus_user": "user|own", "merged_minus_user": "user|own", "own_minus_system": "own|system",
               "user_minus_own": "user|own"}


def swap_na(key, swap):
    """-> {contrast: why it is N/A}, the one rule for ld_read and analyze_model. swap: a run's (or check's) swap_check
    record. A model whose swap is asserted has none. Otherwise every contrast relying on a swap the record shows is not
    one token; without a record, all of them."""
    if MODELS[key]["swap"]:
        return {}
    if swap is None:
        return {n: f"swap not asserted for {key} and no swap record given" for n in SWAP_RELIES}
    return {n: f"the {p.replace('|', ' / ')} swap is not one token in {key} (recorded, not asserted)"
            for n, p in SWAP_RELIES.items() if p in swap and not swap[p]["one_token"]}


def cube(df, arm, bug):
    """-> ([task, quality (bug, correct), wording] LD of one arm, tasks). Tasks: those with the bug version; the
    correct version as in kernels() (the model's own passing solution for natural bugs where it exists)."""
    d = df[df.arm == arm]
    tasks = sorted(set(df.task_id[df.version == bug]))
    words = sorted(set(df.wording))
    has_nat = set(d.task_id[d.version == "correct_natural"])
    cv = np.where((bug == "natural") & d.task_id.isin(has_nat), "correct_natural", "correct")
    out = [d[d.version == v].pivot(index="task_id", columns="wording", values="ld").reindex(index=tasks, columns=words)
           .to_numpy(float) for v in (bug, cv)]
    return np.stack(out, 1), tasks


def mean_ci(D, B=None):
    """D [task, wording], NaN = missing. -> est (mean of per-task means), task-jackknife 95% CI (the task-only CI) and a
    two-way task x wording percentile bootstrap (pooled over present cells)."""
    B = B or BOOT_B
    M = np.isfinite(D)
    keep = M.any(1)
    M = M[keep].astype(np.float64)
    D = np.where(M > 0, D[keep], 0.0)
    n, W = D.shape
    if n < 2:
        return dict(est=float(D.sum() / M.sum()) if n else None, n=n, ci95=None, twoway_ci95=None)
    m = (D * M).sum(1) / M.sum(1)
    c = jackknife(m.mean(), (m.sum() - m) / (n - 1))
    rng = np.random.default_rng(SEED)
    C = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    WC = (rng.integers(W, size=(B, W))[:, :, None] == np.arange(W)).sum(1).astype(np.float64)   # wording counts
    with np.errstate(invalid="ignore"):
        draws = np.einsum("bn,nw,bw->b", C, D * M, WC) / np.einsum("bn,nw,bw->b", C, M, WC)
    c["twoway_ci95"] = [float(x) for x in np.nanquantile(draws, [0.025, 0.975])]
    return c


def adjusted_interaction(cubes, anchor=False):
    """scripts/qr_g4_adjusted_interaction.py's run(), imported unchanged: the bug x arm interaction of own - ref,
    adjusted for the MERGED arm's LD in every model (advisor amendment, pre-data 2026-12-22), baseline and effect on
    disjoint wordings (run()'s splits). anchor: also the user-baseline term, with G4's own call shape
    (run(c, idx) and run(c, idx, "merged") on {user, own, merged}), for continuity."""
    import importlib
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    Q = importlib.import_module("qr_g4_adjusted_interaction")
    res = dict(baseline_arm="merged", script_sha256=L.sha_file(Q.__file__), B=Q.B)
    if not {"own", "merged"} <= set(cubes):
        res["skipped"] = "needs the own and merged arms"
        return res
    W = cubes["own"][0].shape[2]
    if W < 3:
        res["skipped"] = f"{W} wordings: disjoint baseline / effect splits need 3"
        return res

    def complete(c):                                        # tasks with every wording in every arm used
        ok = np.all([np.isfinite(v).all((1, 2)) for v in c.values()], 0)
        n = int(ok.sum())
        idx = np.random.default_rng(SEED).integers(n, size=(Q.B, n)) if n >= 10 else None
        return {k: v[ok] for k, v in c.items()}, idx, dict(n_tasks=n, n_dropped=int((~ok).sum()))

    for ref in ("user", "merged"):
        if ref not in cubes:
            continue
        # run() reads its baseline from c["user"]: the merged cube goes in that slot
        c, idx, info = complete({"user": cubes["merged"][0], "own": cubes["own"][0], "ref": cubes[ref][0]})
        res[f"own_minus_{ref}"] = dict(info, **(Q.run(c, idx, "ref") if idx is not None else
                                                dict(skipped="fewer than 10 complete tasks")))
    if anchor and "user" in cubes:
        c, idx, info = complete({a: cubes[a][0] for a in ("user", "own", "merged")})
        res["user_baseline"] = dict(info, **(dict(own_minus_user=Q.run(c, idx), own_minus_merged=Q.run(c, idx, "merged"))
                                             if idx is not None else dict(skipped="fewer than 10 complete tasks")))
    return res


def sdt(cubes):
    """d' and c per arm (own, merged) and own - merged, from 'reject' = LD < 0: hit = P(reject | bug), fa = P(reject |
    correct), log-linear corrected ((k + 0.5) / (n + 1)); d' = z(hit) - z(fa), c = -0.5 (z(hit) + z(fa)). Task-jackknife
    95% CI and a two-way task x wording percentile bootstrap (B = BOOT_B). Pre-ruled reading (addendum 3; OPEN 21)."""
    from scipy.special import ndtri
    arms = [a for a in ("own", "merged") if a in cubes]
    if len(arms) < 2:
        return None
    X = {a: cubes[a][0] for a in arms}                      # [task, (bug, correct), wording]
    ok = np.all([np.isfinite(x).all(1) for x in X.values()], 0)          # [task, wording]: both qualities present
    M = ok.astype(np.float64)
    R = {a: np.where(np.isfinite(x), x < 0, False).astype(np.float64) for a, x in X.items()}
    n, W = M.shape

    def stats(kb, kc, nb, nc):
        zh, zf = ndtri((kb + 0.5) / (nb + 1)), ndtri((kc + 0.5) / (nc + 1))
        return zh - zf, -0.5 * (zh + zf)

    def sums(a, wt, wwt):                                   # weights [.., n], [.., W] -> rejects and counts
        kb = np.einsum("...n,nw,...w->...", wt, R[a][:, 0] * M, wwt)
        kc = np.einsum("...n,nw,...w->...", wt, R[a][:, 1] * M, wwt)
        nn = np.einsum("...n,nw,...w->...", wt, M, wwt)
        return kb, kc, nn, nn

    one_t, one_w = np.ones(n), np.ones(W)
    loo_t = 1.0 - np.eye(n)                                 # [n, n]: leave task i out
    rng = np.random.default_rng(SEED)
    C = rng.multinomial(n, np.full(n, 1 / n), size=BOOT_B).astype(np.float64)
    WC = (rng.integers(W, size=(BOOT_B, W))[:, :, None] == np.arange(W)).sum(1).astype(np.float64)
    full, loo, boot = {}, {}, {}
    for a in arms:
        full[a] = stats(*sums(a, one_t, one_w))
        loo[a] = stats(*sums(a, loo_t, np.broadcast_to(one_w, (n, W))))
        boot[a] = stats(*sums(a, C, WC))
    out = {}

    def pack(est, lo, bt):
        c = jackknife(est, lo)
        c["twoway_ci95"] = [float(x) for x in np.nanquantile(bt, [0.025, 0.975])]
        return c
    for a in arms:
        out[a] = {m: pack(float(full[a][i]), loo[a][i], boot[a][i]) for i, m in enumerate(("d_prime", "c"))}
    out["own_minus_merged"] = {m: pack(float(full["own"][i] - full["merged"][i]), loo["own"][i] - loo["merged"][i],
                                       boot["own"][i] - boot["merged"][i]) for i, m in enumerate(("d_prime", "c"))}
    out["n_tasks"] = int(ok.any(1).sum())
    return out


def ld_read(df, key, adjusted=True, pairs=None, metrics=None, swap=None):
    """One run -> {bug: {n_tasks, pairs {name: {excluded, ld | p_mean_sigmoid | p_share_ld_gt0: {bug, correct,
    bug_minus_correct}} or {na: reason} (swap_na)}, adjusted}}. Paired within (task, version, wording): both arms are rows of one batch.
    pairs / metrics: subsets, for the simulation's speed only (analyze uses all). swap: the run's swap_check."""
    df = blank_unclosed(df)
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
    share = lambda x: np.where(np.isfinite(x), (x > 0).astype(np.float64), np.nan)
    out, na = {}, swap_na(key, swap)
    for bug in BUG_TYPES:
        if not (df.version == bug).any():
            continue
        need = set(ARMS) if pairs is None and adjusted else {x for n in (pairs or LD_PAIRS) for x in LD_PAIRS[n]}
        cubes = {a: cube(df, a, bug) for a in ARMS if a in need and (df.arm == a).any()}
        cell = dict(n_tasks=len(next(iter(cubes.values()))[1]), pairs={})
        for name, (a, b) in LD_PAIRS.items():
            if pairs is not None and name not in pairs:
                continue
            if a not in cubes or b not in cubes:
                cell["pairs"][name] = None
                continue
            if name in na:
                cell["pairs"][name] = dict(na=na[name])
                continue
            r = dict(excluded=LD_EXCLUDED.get((base_of(key), name)))
            for metric, f in (("ld", lambda x: x), ("p_mean_sigmoid", sig), ("p_share_ld_gt0", share)):
                if metrics is not None and metric not in metrics:
                    continue
                d = f(cubes[a][0]) - f(cubes[b][0])
                r[metric] = dict(bug=mean_ci(d[:, 0]), correct=mean_ci(d[:, 1]), bug_minus_correct=mean_ci(d[:, 0] - d[:, 1]))
            cell["pairs"][name] = r
        if adjusted:
            cell["adjusted"] = adj = adjusted_interaction(cubes, base_of(key) in LENIENCE_ANCHORS)
            for ref in ("user", "merged"):
                if f"own_minus_{ref}" in na and f"own_minus_{ref}" in adj:
                    adj[f"own_minus_{ref}"] = dict(na=na[f"own_minus_{ref}"])
        if pairs is None:
            cell["sdt"] = sdt(cubes)
        out[bug] = cell
    return out


def analyze_model(df, meta):
    """One run. -> dict(compliance, cells {bug: {auc, contrasts, ...}})."""
    share, parsed = float(df.verdict_share.mean()), float(df.parsed.mean())
    res = dict(compliance=dict(verdict_share=share, greedy_parsed=parsed, closed=float(df.closed.mean()),
                               ok=share >= COMPLIANCE and parsed >= COMPLIANCE), cells={},
               arms=sorted(set(df.arm)), arms_na=meta.get("arms_na", {}))
    df = blank_unclosed(df)
    na = swap_na(meta.get("model", df.model.iloc[0]), meta.get("swap_check"))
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
            if name in na:
                cell["contrasts"][name] = dict(na=na[name])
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


# ---------------------------------------------------------------- LENIENCE row (ruling (b), 2026-12-22)
LENIENCE_BAR = 0.5         # LD; point estimate >= this AND two-way task x wording 95% lower bound > 0
LENIENCE_ANCHORS = ("qwen8b", "llama8b")   # generated the hypothesis: never counted, in any bug type (advisor ruling)
POWER_FILE = os.path.join(ROOT, "results", "synthetic", "effect_map_lenience_power_calibrated.json")
POWER_MIN, FPR_MAX = 0.8, 0.05
P_SCALES = ("p_mean_sigmoid", "p_share_ld_gt0")     # reported beside LD (advisor addition to ruling (b))


def ci_side(c):
    """+1 if the two-way 95% CI lies above 0, -1 below, 0 if it covers 0 (None without a CI)."""
    if not c or c.get("twoway_ci95") is None:
        return None
    lo, hi = c["twoway_ci95"]
    return 1 if lo > 0 else -1 if hi < 0 else 0


def scale_flags(ld_c, p_c, ld_fires):
    """Per model, per P scale: disagree = LD declared but P's CI does not lie above 0, or LD not declared but P's CI
    excludes 0; reversal = LD's and P's CIs exclude 0 on opposite sides."""
    side, lside = ci_side(p_c), ci_side(ld_c)
    if side is None:
        return dict(p_ci_side=None, disagree=None, reversal=None)
    return dict(p_ci_side=side, disagree=bool((ld_fires and side != 1) or (not ld_fires and side != 0)),
                reversal=bool(lside and side and lside != side))


def lenience_tally(per, ld):
    """per: {base key: analyze_model result}; ld: {base key: ld_read result}. Per bug type: a model is declared when
    own - merged LD on BUGGED code has est >= LENIENCE_BAR and twoway_ci95[0] > 0. The row fires in a bug type with
    >= MIN_MODELS declared models from >= MIN_FAMILIES families (FAMILIES). Exclusions as in the AUC tally (QR reading,
    OPEN 21): replication anchors, compliance, Mistral-7B (ruling 4: own - merged is T's template confound), natural
    cells under 60 tasks. Reported beside: the baseline-adjusted bug x arm term, own - filler, own - system; for each
    of these pairs LD and both P scales with CIs. Bar outcome on each scale: LD (decides) as above; a P scale counts a
    model when its two-way CI lies above 0 (no point bar: 0.5 LD has no P equivalent), same model and family counts.
    Per model, `scales` flags an LD / P disagreement or reversal (scale_flags)."""
    out = {}
    for bug in BUG_TYPES:
        yes, no, excluded, beside = [], [], {}, {}
        p_yes = {sc: [] for sc in P_SCALES}
        for key in BASE_KEYS:
            r, l = per.get(key), (ld or {}).get(key)
            if r is None or l is None:
                continue
            cell = l.get(bug)
            c = cell and cell["pairs"].get("own_minus_merged")
            if key in LENIENCE_ANCHORS:
                excluded[key] = "replication anchor (generated the hypothesis; reported beside, not counted)"
            elif not r["compliance"]["ok"]:
                excluded[key] = "compliance below 0.90"
            elif c is None:
                excluded[key] = "bug type not run or arm N/A"
            elif c.get("excluded"):
                excluded[key] = c["excluded"]
            elif bug == "natural" and cell["n_tasks"] < MIN_NATURAL:
                excluded[key] = f"{cell['n_tasks']} natural tasks (< {MIN_NATURAL})"
            else:
                b = c["ld"]["bug"]
                ok = b["est"] is not None and b["twoway_ci95"] is not None
                (yes if ok and b["est"] >= LENIENCE_BAR - 1e-12 and b["twoway_ci95"][0] > 0 else no).append(key)
                for sc in P_SCALES:
                    if ci_side((c.get(sc) or {}).get("bug")) == 1:
                        p_yes[sc].append(key)
            if cell:
                adj = (cell.get("adjusted") or {}).get("own_minus_merged") or {}
                bug_of = lambda n: {m: ((cell["pairs"].get(n) or {}).get(m) or {}).get("bug")
                                    for m in ("ld",) + P_SCALES}
                fires = key in yes
                if key in LENIENCE_ANCHORS and c is not None:              # the bar outcome, as a replication only
                    b = c["ld"]["bug"]
                    fires = bool(b["est"] is not None and b["twoway_ci95"] is not None and
                                 b["est"] >= LENIENCE_BAR - 1e-12 and b["twoway_ci95"][0] > 0)
                beside[key] = dict(
                    role="replication anchor, not counted" if key in LENIENCE_ANCHORS else "counted",
                    sdt=cell.get("sdt"),
                    own_minus_merged=bug_of("own_minus_merged"), ld_declared=fires,
                    adjusted_bug_x_arm=adj.get("common_mean_over_splits_twoway"),
                    **{n: bug_of(n) for n in ("own_minus_filler", "own_minus_system")},
                    na={n: cell["pairs"][n]["na"] for n in ("own_minus_filler", "own_minus_system")
                        if "na" in (cell["pairs"].get(n) or {})},
                    **({"adjusted_user_baseline": {n: v["common_mean_over_splits_twoway"] for n, v in
                                                   ((cell.get("adjusted") or {}).get("user_baseline") or {}).items()
                                                   if n.startswith("own_minus_")}} if key in LENIENCE_ANCHORS else {}),
                    scales={sc: scale_flags(bug_of("own_minus_merged")["ld"], bug_of("own_minus_merged")[sc], fires)
                            for sc in P_SCALES})
        fam = sorted({MODELS[k]["family"] for k in yes})
        reach = lambda ks: len(ks) >= MIN_MODELS and len({MODELS[k]["family"] for k in ks}) >= MIN_FAMILIES
        out[bug] = dict(declared=yes, not_declared=no, excluded=excluded, families=fam, beside=beside,
                        fires=reach(yes), fires_by_scale=dict(ld=reach(yes), **{sc: reach(p_yes[sc]) for sc in P_SCALES}),
                        p_ci_above_0=p_yes,
                        replication={k: beside[k]["ld_declared"] for k in LENIENCE_ANCHORS if k in beside},
                        disagreements=sorted(k for k, v in beside.items() if k in yes + no and any(
                            (f or {}).get("disagree") or (f or {}).get("reversal") for f in v["scales"].values())))
    return out


def power_label(results, noise="pooled"):
    """results: the power study's {cell: {...}} (scripts/test_effect_map_synth.py --lenience-calibration). -> dict with
    power (+1.5 in exactly 3 non-anchor families), FPR (null) and the row's label (advisor ruling, 2026-12-22)."""
    cell = lambda sc: next(v for v in results.values() if v["scenario"] == sc and v.get("noise", "grid") == noise)
    pw, fpr = cell("plus1.5_min3"), cell("null")
    ok = pw["fires_any"] >= POWER_MIN and fpr["fires_any"] < FPR_MAX
    return dict(noise=noise, tau=pw["tau"], sigma=pw["sigma"], power_min3=pw["fires_any"],
                power_ci95=pw["fires_any_ci95"], fpr=fpr["fires_any"], fpr_ci95=fpr["fires_any_ci95"], seeds=pw["seeds"],
                label="enabled" if ok else f"underpowered at calibrated noise (power {pw['fires_any']:.2f})")


def power_state(path=POWER_FILE):
    if not os.path.exists(path):
        return dict(label="power study missing: run scripts/test_effect_map_synth.py --lenience-calibration", file=None)
    d = json.load(open(path))
    lab = power_label(d["results"])
    if d.get("effect_map_sha256") != L.sha_file(os.path.abspath(__file__)):
        lab["label"] += " (power study ran on another version of this script: rerun it)"
    return dict(lab, file=os.path.relpath(path, ROOT), sha256=L.sha_file(path))


ROLE_ROW_LABEL = "not decidable for generalisation; reported for anchors"
ROLE_BESIDE, ROLE_BESIDE_NOTE = ("qwen4b",), "descriptive, not in the verdict"


def role_row(per):
    """Advisor amendment (pre-data, 2026-12-22): the AUC role row is descriptive. It reports the anchors' own - system
    contrast beside R, R_same and S, and does not enter the verdict. qwen4b's own - system is listed beside the anchors
    (advisor, 2026-12-22): descriptive, not in the verdict."""
    anchors = {k: dict(compliance_ok=per[k]["compliance"]["ok"],
                       cells={b: {n: c["contrasts"].get(n) for n in ("own_minus_system", "R", "R_same", "S")}
                              for b, c in per[k]["cells"].items()}) for k in LENIENCE_ANCHORS if k in per}
    beside = {k: dict(note=ROLE_BESIDE_NOTE, compliance_ok=per[k]["compliance"]["ok"],
                      cells={b: dict(own_minus_system=c["contrasts"].get("own_minus_system"))
                             for b, c in per[k]["cells"].items()}) for k in ROLE_BESIDE if k in per}
    return dict(label=ROLE_ROW_LABEL, enters_verdict=False, anchors=anchors, beside=beside)


def decide(per, think_pairs, ld=None):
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

    rows = dict(scale_or_reasoning=[], layout=[], reached=[k for k, t in tally.items() if t["reaches"]])
    for bug in BUG_TYPES:
        for con in ("T", "R", "R_same"):
            t = tally[f"{bug}:{con}"]
            if not t["reaches"]:
                continue
            why = dict(size_split=size_split(t), think_pairs_met=think_count(bug, "met"),
                       think_pairs_met_signed=think_count(bug, "met_signed"))
            if why["size_split"] or why["think_pairs_met"] >= 2:
                rows["scale_or_reasoning"].append(dict(bug=bug, contrast=con, **why))
        if tally[f"{bug}:L"]["reaches"] and not tally[f"{bug}:R"]["reaches"]:
            rows["layout"].append(dict(bug=bug, models=tally[f"{bug}:L"]["declared"]))
    fired = next((n for n in ("scale_or_reasoning", "layout") if rows[n]), None)
    if fired is None:
        if not rows["reached"]:
            fired = "small_everywhere"
        elif {k.split(":")[1] for k in rows["reached"]} <= {"T", "S"}:           # ruling 3
            fired = "unpatterned_effect"
        else:
            fired = "no_row"             # still uncovered: e.g. R reaches (the role row no longer enters the verdict)
    missing = [k for k in BASE_KEYS if k not in per]
    triggers = dict(unpatterned_effect="descriptive: ONE targeted follow-up card; no paper, no STOP",
                    no_row="descriptive outcome: no row of the decision table fired; the tally is reported as it is "
                           "(advisor, 2026-12-22)")
    len_t = lenience_tally(per, ld) if ld is not None else None
    rows["lenience"] = [b for b, t in (len_t or {}).items() if t["fires"]]
    return dict(verdict=fired, triggers=triggers.get(fired, "see DESIGN_EFFECT_MAP.md section 6"),
                provisional=bool(missing), models_missing=missing, rows=rows, role_row=role_row(per), tally=tally,
                lenience=dict(fires=bool(rows["lenience"]), bug_types=rows["lenience"], power=power_state(),
                    reading=("lenience is a criterion shift, not a discrimination loss (pre-ruled, advisor 2026-12-22; "
                             "see each model's sdt: c and d')") if fired == "small_everywhere" and rows["lenience"]
                    else None, bar=dict(
                    point=LENIENCE_BAR, ci="two-way task x wording 95% lower > 0", contrast="own - merged LD, bugged",
                    models=MIN_MODELS, families=MIN_FAMILIES, eligible="non-anchor models only",
                    anchors=list(LENIENCE_ANCHORS)), tally=len_t,
                    note="ruling (b): a row beside the AUC rows, which are unchanged; 'verdict' is the AUC table's"))


def read_run(path, key):
    csv = os.path.join(path, key, f"effect_map_{key}.csv")
    if not os.path.exists(csv):
        return None
    meta = json.load(open(csv[:-4] + ".meta.json"))
    assert meta["model"] == key and L.sha_file(csv) == meta["csv_sha256"], f"{csv}: sha differs from its meta"
    df = pd.read_csv(csv, dtype={"task_id": str})
    return df, meta


# ---------------------------------------------------------------- two script versions (advisor, 2026-12-23, option 1)
# The Qwen3-4B Mac run was scored before the Mistral-Small tokenizer fix. analyze accepts exactly two versions: this file
# (hashed when analyze runs; every run records the sha of the file that scored it) and, for Qwen3-4B only, OLD_SCRIPT_SHA.
OLD_SCRIPT_SHA = "3deb685b9ec1409a0dcfa67bad3ae49078739bf65891ab47b6c7523385fa4dfa"
OLD_SCRIPT_BLOB = "e364e0e07acb1a5a99ae1f16bb2806536263be82"      # the same bytes as a git object
OLD_SCRIPT_MODELS = ("qwen4b",)                                   # the runs declared at that sha
# Exempt from the old / new prompt comparison, exactly these: mistral24b (its tokenizer load changed on purpose) and the
# two gpt-oss reasoning runs (the old script cannot build their prompts: its answer_ids aborts on them).
CHANGED_MODELS = ("mistral24b", "gptoss_low", "gptoss_high")
CHANGED_DEFS = ("_m", "MODELS", "load_tokenizer", "answer_ids", "analyze")   # the only old definitions that may differ
GUARD_DEFS = ("OLD_SCRIPT_SHA", "OLD_SCRIPT_BLOB", "OLD_SCRIPT_MODELS", "CHANGED_MODELS", "CHANGED_DEFS", "GUARD_DEFS",
              "load_old_script", "code_outside_the_change", "prompt_record", "run_natural", "check_script_versions")


def load_old_script():
    """-> (the module at OLD_SCRIPT_SHA, read from git; its source)."""
    import hashlib, subprocess, types
    r = subprocess.run(["git", "cat-file", "blob", OLD_SCRIPT_BLOB], cwd=ROOT, capture_output=True)
    assert r.returncode == 0 and hashlib.sha256(r.stdout).hexdigest() == OLD_SCRIPT_SHA, (
        f"cannot read effect_map.py {OLD_SCRIPT_SHA[:8]} from git (blob {OLD_SCRIPT_BLOB[:8]}): analyze must run in a clone "
        "that holds it")
    mod = types.ModuleType("effect_map_old")
    mod.__file__ = os.path.abspath(__file__)                       # same ROOT, pins and data
    exec(compile(r.stdout, "effect_map_old", "exec"), mod.__dict__)
    return mod, r.stdout.decode()


def code_outside_the_change(source):
    """Every top-level statement of a version of this file except the changed definitions and the guard itself."""
    import ast
    skip, keep = set(CHANGED_DEFS + GUARD_DEFS), []
    for n in ast.parse(source).body:
        if isinstance(n, ast.FunctionDef):
            names = {n.name}
        else:
            names = {t.id for t in n.targets if isinstance(t, ast.Name)} if isinstance(n, ast.Assign) else set()
        if not (names and names <= skip):
            keep.append(ast.dump(n))
    return keep


def prompt_record(g, key, nat, pins_path=PINS_PATH):
    """Every string and token id that run and gen feed model `key`, built by the script whose namespace is g."""
    log, enc = [], g["encode"]

    def logged(tok, s):
        ids = enc(tok, s)
        log.append((s, ids))
        return ids
    g["encode"] = logged
    try:
        spec, rev = g["MODELS"][key], g["revision"](key, pins_path)
        tok = g["load_tokenizer"](key, rev, g["pins"](pins_path)[g["base_of"](key)].get("template_sha"))
        log.clear()                                                # loading is not a prompt (the canary encodes)
        arms, na = g["probe_arms"](tok, spec)
        ids, join = g["answer_ids"](tok, spec), g["assistant_join"](tok, spec)
        tasks = g["load_base"]()
        tasks = g["select_tasks"](spec, g["with_natural"](tasks, nat) if nat else tasks)
        rows = [r for t in tasks for b in g["build_block"](tok, spec, t, arms, ids, join)[0] for r in b]
        if spec["base"] is None:                                   # natural-bug sampling runs for base models only
            for _, T, _ in g["gen_tasks"](key):
                msgs = [{"role": "system", "content": g["SYSTEM"]}, {"role": "user", "content": T}]
                g["encode"](tok, g["gen_prompt"](tok, spec, msgs))
        return dict(arms=arms, arms_na=na, answer_ids=ids, assistant_join=join, prefill=spec["prefill"], rows=rows,
                    strings_and_ids=log)
    finally:
        g["encode"] = enc


def run_natural(results, key, meta):
    """The natural-items file the run was scored on (found by its sha; under the results root or this repo), or None."""
    want = (meta.get("natural") or {}).get("file_sha256")
    if not want:
        return None
    for root in (results, os.path.join(ROOT, "results", "cloud", "effect_map")):
        path = os.path.join(root, "items", f"{base_of(key)}.json")
        if os.path.exists(path) and L.sha_file(path) == want:
            return json.load(open(path))
    raise AssertionError(f"{key}: the natural items the run was scored on (sha {want[:8]}) are not found: cannot compare")


def check_script_versions(results, runs):
    """runs: {model: (frame, meta)}. Every run was scored by this file, or is a declared OLD_SCRIPT_SHA run; if one is,
    every model but CHANGED_MODELS must get byte-identical prompts, token ids and answer ids from both versions, on its
    run's own items. -> the record written to the analysis."""
    me = L.sha_file(os.path.abspath(__file__))
    by = {k: m.get("script_sha256") for k, (_, m) in runs.items()}
    bad = {k: s for k, s in by.items() if not (s == me or (s == OLD_SCRIPT_SHA and k in OLD_SCRIPT_MODELS))}
    assert not bad, (f"runs were scored by different versions of the script: {bad}; accepted: {me} (this file) and, for "
                     f"{OLD_SCRIPT_MODELS} only, {OLD_SCRIPT_SHA}")
    out = dict(scored_by=by, this_script=me, compared_with_old=[])
    if OLD_SCRIPT_SHA not in by.values():
        return out
    old, source = load_old_script()
    assert code_outside_the_change(source) == code_outside_the_change(open(os.path.abspath(__file__)).read()), (
        f"this file differs from {OLD_SCRIPT_SHA[:8]} outside {CHANGED_DEFS}: runs of both versions cannot be pooled")
    for k, spec in MODELS.items():
        if k != "mistral24b":                                      # the only registry entry that changed
            new = {f: v for f, v in spec.items() if f != "regex_canary"}
            assert new == old.MODELS[k] and spec["regex_canary"] is None, f"{k}: model registry differs from the old script"
    out["not_compared"] = sorted(set(runs) & set(CHANGED_MODELS))
    for k in sorted(set(runs) - set(CHANGED_MODELS)):
        nat = run_natural(results, k, runs[k][1])
        a, b = prompt_record(old.__dict__, k, nat), prompt_record(globals(), k, nat)
        diff = [f for f in a if a[f] != b[f]]
        assert not diff, (f"{k}: {diff} differ between the script at {OLD_SCRIPT_SHA[:8]} and this file: runs of both "
                          "versions cannot be pooled")
        out["compared_with_old"].append(k)
    return out


def analyze(results, out):
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    runs = {k: r for k in MODELS if (r := read_run(results, k))}
    assert runs, f"no finished run under {results}"
    limited = sorted(k for k, (_, m) in runs.items() if m.get("tasks_limit"))
    assert not limited, f"runs limited by --tasks are dry runs, not data: {limited}"
    versions = check_script_versions(results, runs)
    per = {k: analyze_model(*r) for k, r in runs.items()}
    for k, (_, m) in runs.items():
        per[k]["hardware"] = hardware(m.get("attempts") or [])
    think_pairs = {}
    for on, off in THINK_PAIRS:
        if on in runs and off in runs and per[on]["compliance"]["ok"] and per[off]["compliance"]["ok"]:
            think_pairs[on] = {b: c for b in BUG_TYPES if (c := paired_think(runs[on][0], runs[off][0], b))}
    pads = {k: m.get("pad_rule") for k, (_, m) in runs.items()}
    configs = {p.get("config") for k, p in pads.items() if p and not MODELS[k]["pad_fixed"]}
    assert len(configs) <= 1, f"runs scored under different pad_to_max settings: {pads}"
    ld = {k: ld_read(df, k, swap=m.get("swap_check")) for k, (df, m) in runs.items()}
    decision = decide({k: v for k, v in per.items() if k in BASE_KEYS}, think_pairs,
                      {k: v for k, v in ld.items() if k in BASE_KEYS})
    decision["pad_rules"] = pads                                     # ruling (a): mixing, if allowed, is disclosed
    no_nat = sorted(k for k in per if k in BASE_KEYS and "natural" not in per[k]["cells"])
    decision.update(models_without_natural=no_nat, provisional=decision["provisional"] or bool(no_nat))
    res = dict(card="effect_map", bar=dict(point=BAR, ci="task jackknife 95% lower > 0", models=MIN_MODELS,
                                           families=MIN_FAMILIES),
               decision=decision,
               models=per, hardware_note=HARDWARE_NOTE, think_pairs=think_pairs, ratified=RATIFIED, open=OPEN,
               ld_read=dict(note="the E4 / E4b / E4c / E6 lenience contrasts per run (QR G3 2026-12-22). The "
                                 "lenience row (decision.lenience) uses own_minus_merged ld bug twoway_ci95; the rest "
                                 "is reported. P: p_mean_sigmoid and p_share_ld_gt0 are separate metrics.",
                            runs=ld, families=FAMILIES),
               inputs={k: m["csv_sha256"] for k, (_, m) in runs.items()}, script_versions=versions,
               script_sha256=L.sha_file(os.path.abspath(__file__)))
    write_json(out, res)
    d = res["decision"]
    note = f" (PROVISIONAL: models missing {d['models_missing']}, without natural bugs {no_nat})" if d["provisional"] else ""
    print(f"verdict {d['verdict']}{note}; lenience row fires: {d['lenience']['fires']} {d['lenience']['bug_types']}")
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
    swaps, longest, rows, shown = None, 0, 0, None
    for t in tasks:
        batches, sw = build_block(tok, spec, t, arms, ids, join)
        swaps = merge_swaps(swaps, sw)
        if shown is None:                                       # disclose every non-one-token swap on the first prompt
            at = {r["arm"]: r["toks"] for r in batches[0] if r["version"] == "correct"}
            shown = dict(task_id=t["id"], version="correct", wording=1,
                         pairs={p: token_ops(tok, *(at[a] for a in p.split("|")))
                                for p, v in sw.items() if not v["one_token"]})
        longest = max([longest] + [len(r["toks"]) for b in batches for r in b])
        rows += sum(map(len, batches))
    res = dict(model=key, revision=rev, template_sha=L.sha_text(tok.chat_template), arms=list(arms), arms_na=na,
               answer_ids={k: [list(v), tok.convert_ids_to_tokens(list(v))] for k, v in ids.items()}, assistant_join=join,
               swap_check=swaps, swap_asserted=spec["swap"], tasks=len(tasks), prompts_without_natural=rows,
               longest_prompt_tokens=longest)
    if shown["pairs"]:
        res["swap_token_diff"] = shown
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
        if name == "run":
            p.add_argument("--pad-to-max", action="store_true",
                           help="pad every batch to the run's largest (ruling (a)); pins.json pad_to_max does it for all")
            p.add_argument("--pad-gate", help="CUDA rows gate file pad_gate_<partition>_<model>.json (rule (a) on Delta): read, or written by the "
                                                "model's first run on the partition")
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
        run(a.model, a.out, a.natural, a.max_minutes, a.tasks, pad_to_max=a.pad_to_max, pad_gate=a.pad_gate)
    else:
        analyze(a.results, a.out)


if __name__ == "__main__":
    main()
