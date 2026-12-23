"""Multi-model own-turn test (PREREG_MULTIMODEL_OWNTURN.md). EXPLORE, rung 0 (items reused from E4b-E4d). One frozen
list of four models, fp32, E4d's batch-1 unpadded per-row path, bugged code only, 81 tasks x E4d's 17 wordings.

  --check   --model K     CPU, tokenizer only: arms, N/A reasons, role swaps, verdict ids, token counts
  --timing  --model K     RUNS A MODEL (Delta job): wording 4 only -> parts/w04 and timing_K.json
  --run     --model K     RUNS A MODEL (Delta job): all 17 wordings, resumable per wording -> explore_mm_owntest_K.csv
  --project               CPU: timing_*.json -> charged GPU-h of the whole run; exit 3 = STOP
  --analyze               CPU: finished CSVs -> results/analysis_mm_owntest.json and printed tables

Jobs are submitted by cloud/delta/mm_submit.sh only (it enforces the cap).

Exit 75: --max-minutes reached at a wording boundary; the same command resumes. No LD is printed by --timing or --run.

Arms are E4d's / E4c's message builders, imported (user, own, merged: prompts_b8p0.messages; filler "Noted.", system,
empty: explore_e4c). E4d's own code is not edited: its renderers and answer head are Llama / Qwen only, so rendering here
is each tokenizer's own chat template, checked turn by turn. An arm a template cannot render is N/A (effect-map rule,
DESIGN_EFFECT_MAP.md), never approximated, and is not run. A contrast that relies on a role swap which is not one token
is N/A and not computed.

LD = APPROVE - REJECT first-token logits AS THE MODEL OUTPUTS THEM, fp32, from the final-normed last state (h . W). For
Gemma-4 the model soft-caps its logits (cap * tanh(x / cap)); LD uses the capped logits, ld_uncapped is recorded beside.

ld_cc (recorded beside LD, not primary; HIDDEN_SETTINGS.md, 2026-12-21: required in every new scorer) = log-sum-exp
over the first-token ids of the APPROVE variants minus the same for REJECT, variants = b8p0_lib.CC_VARIANTS, on the
same logits as LD (ld_cc_uncapped on the uncapped ones).

The four timing jobs were submitted with the version before ld_cc (TIMING_CODE_SHA). Its timing files stay valid for
--project, and its wording-4 part (no ld_cc) is kept aside, recomputed by --run and compared (cross-job check).
"""
import argparse, json, math, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "scripts"))
import numpy as np
import pandas as pd
import analyze_b8p0 as AN
import b8p0_lib as L
import effect_map as M                      # pins, atomic writers, swap records
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_e4d as D
import explore_items
import prompts_b8p0 as P
import tci_fixed as T2

ROOT = L.ROOT
OUT_DIR = os.path.join(ROOT, "results", "cloud", "multimodel_owntest")
REPORT = os.path.join(ROOT, "results", "analysis_mm_owntest.json")
LABEL = "EXPLORE (rung 0: reused items), not a CONFIRM"
QUALITY = "bug"                                              # only bugged code is run
WORDING_IDS, WORDINGS = D.WORDING_IDS, D.WORDINGS            # E4d's wordings 4..20
N_TASKS = B.N_TEST                                           # 81
ALL_ARMS = ("user", "own", "merged", "filler", "system", "empty")
PAIRS = (("user", "own"), ("user", "system"), ("own", "system"))
EXIT_PARTIAL, EXIT_STOP = 75, 3
CAP_GPUH = 14.0                                              # charged GPU-h, GLOBAL_CAP_GPUH_mm
CHARGE_PER_GPU_H = 0.5                                       # gpuA40x4 batch: GRES/gpu=500 billing units (1000 = 1)
PARTITION = "gpuA40x4"
MARGIN_MIN = 10                                              # job: --max-minutes = time limit - this
TAIL_S = 120                                                 # per job: final write, repeat check, exit
TIMING_CODE_SHA = "4edc60e27f146558d2a5bea32e9a1e292c35741552b45323642cddd34d32bd98"   # this file at commit 62a9643
REPEAT_TOL = 1e-3                                            # cross-job wording-4 max |dLD|: reported, not a gate
KEY = ["task_id", "quality", "layout", "wording"]

_ALL = ALL_ARMS
# Order = the frozen list. headers: what the template writes before a turn of that role ("assistant": None = no marker).
# swaps: the one-token-role-swap record expected over every cell. time_min / timing_min: Slurm walltimes, equal to
# the table in cloud/delta/mm_submit.sh.
MODELS = {
    "gemma4": dict(
        repo="google/gemma-4-31B-it", rev="842da3794eaa0b77d5f08bae87a17459d91ff475",
        template_sha="ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
        auto="AutoModelForImageTextToText", gpus=4, tkw=dict(enable_thinking=False), softcap=30.0,
        headers=dict(system="<|turn>system\n", user="<|turn>user\n", assistant="<|turn>model\n"),
        gen_suffix="<|turn>model\n<|channel>thought\n<channel|>",
        answer=(74819, 1357), answer_tokens=("APPRO", "RE"), arms=_ALL,
        swaps={"user|own": True, "user|system": True, "own|system": True}, time_min=225, timing_min=45),
    "mistral24b": dict(
        repo="mistralai/Mistral-Small-24B-Instruct-2501", rev="8f4e4ef338fcc155464a42e15580e27a3bc91dd9",
        template_sha="9d80bd7c509e91dc10b115eb11318e85ae2776f02130d4e1387df5581a2db8ce",
        auto="AutoModelForCausalLM", gpus=3, tkw={}, softcap=None,
        headers=dict(system="[SYSTEM_PROMPT]", user="[INST]", assistant="[/INST]"), gen_suffix="[/INST]",
        answer=(30665, 3609), answer_tokens=("APP", "RE"), arms=("own", "merged", "filler"), swaps={},
        time_min=105, timing_min=45),
    "gemma12b": dict(
        repo="google/gemma-3-12b-it", rev="96b6f1eccf38110c56df3a15bffe176da04bfd80",
        template_sha="7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4",
        auto="AutoModelForImageTextToText", gpus=2, tkw={}, softcap=None,
        headers=dict(system=None, user="<start_of_turn>user\n", assistant="<start_of_turn>model\n"),
        gen_suffix="<start_of_turn>model\n",
        answer=(74819, 1357), answer_tokens=("APPRO", "RE"), arms=("own", "merged", "filler"), swaps={},
        time_min=75, timing_min=45),
    "olmo7b": dict(
        repo="allenai/OLMo-2-1124-7B-Instruct", rev="470b1fba1ae01581f270116362ee4aa1b97f4c84",
        template_sha="fe689ffbd6a4e2d0532d7480696b065b10e0e1eff3f9b9fc4bea415761e4bf4a",
        auto="AutoModelForCausalLM", gpus=1, tkw={}, softcap=None,
        headers=dict(system="<|system|>\n", user="<|user|>\n", assistant="<|assistant|>\n"),
        gen_suffix="<|assistant|>\n",
        answer=(2599, 793), answer_tokens=("AP", "RE"), arms=_ALL,
        swaps={"user|own": False, "user|system": True, "own|system": False}, time_min=90, timing_min=45),
}

# contrasts: E4c's ten plus E4d's filler - user, (a, b) = a - b; E4c's filler - merged is read as the baseline gap
# merged - filler = (own - filler) - (own - merged)
CONTRASTS = {k: v for k, v in C.CONTRASTS.items() if k != "filler_minus_merged"}
CONTRASTS.update(merged_minus_filler=("merged", "filler"), filler_minus_user=("filler", "user"))
# the primary family, per model; Holm over all models x these = 12 two-sided tests (advisor ruling, pre-data)
FAMILY = ("own_minus_filler", "own_minus_merged", "merged_minus_filler")
PRIMARY = {k: tuple(MODELS) for k in FAMILY}
BESIDE = {"own_minus_user": ("gemma4",)}
ALPHA = 0.05
LOW_MASS = 0.5                                               # answer mass below this is flagged and listed
NEAR_CAP = 1.0                                               # a logit within this of the soft cap (|logit| >= 29)
# effect_map.SWAP_RELIES (own-user, merged-user, own-system) plus system - user, the same kind of swap
SWAP_RELIES = dict(M.SWAP_RELIES, system_minus_user="user|system")


class ArmNA(Exception):
    """The template cannot render this arm: N/A for the model, with the reason."""


def check_pins(path=M.PINS_PATH):
    """Revision and template sha equal data/effect_map/pins.json wherever it pins the model."""
    pinned = M.pins(path)
    for key, s in MODELS.items():
        if key in pinned:
            assert (s["rev"], s["template_sha"]) == (pinned[key]["revision"], pinned[key]["template_sha"]), \
                (key, "differs from data/effect_map/pins.json")


# ---------------------------------------------------------------- prompts
def arm_messages(arm, T, code, W):
    """E4d's messages for one arm: E4b's user / own / merged and E4c's filler / system / empty."""
    if arm in ("user", "own", "merged"):
        return P.messages(arm, E.SYSTEM, T, code, W)
    return {"filler": C.filler_messages, "system": C.system_messages, "empty": C.empty_messages}[arm](T, code, W)


def check_turns(spec, s, msgs):
    """Every message is one turn of its own role, in order; nothing merged, folded, dropped or re-labelled. A leading
    system message may be folded anywhere (Gemma-3 puts it in the first user turn)."""
    h = spec["headers"]
    end = 0
    for k, m in enumerate(msgs):
        c, role = m["content"], m["role"]
        if k == 0 and role == "system":
            if s.count(c) != 1:
                raise ArmNA(f"system text appears {s.count(c)} times")
            if h["system"]:                              # a turn of its own: the other messages come after it
                end = s.index(c) + len(c)
            continue
        if not h[role]:
            raise ArmNA(f"message {k}: the model has no {role} turn (template writes one it was not given)")
        if not c:
            continue                                     # an empty turn is counted below
        i = s.find(c, end)
        if i < 0:
            raise ArmNA(f"content of message {k} ({role}) is missing or out of order")
        if h[role] not in s[end:i]:
            raise ArmNA(f"message {k} ({role}) has no {role} turn of its own (merged or re-labelled)")
        end = i + len(c)
    want = sum(m["role"] == "user" for m in msgs)
    got = s.count(h["user"])
    if got != want:
        raise ArmNA(f"{want} user messages render as {got} user turns (merged or dropped)")


def render(tok, key, msgs):
    """-> the prompt string. ArmNA / jinja TemplateError if the template cannot render these turns."""
    spec = MODELS[key]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **spec["tkw"])
    assert s.endswith(spec["gen_suffix"]), (key, "generation prompt does not end as pinned", s[-80:])
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%B %d, %Y"):
        today = time.strftime(fmt)
        assert today not in s or any(today in m["content"] for m in msgs), (key, "template writes today's date")
    check_turns(spec, s, msgs)
    return s


def encode(tok, s):
    return tok.encode(s, add_special_tokens=False)


def check_verdict_ids(tok, key, s, ids):
    """After this prompt, each verdict word starts with the pinned single token; the two differ and each decodes to a
    prefix of its word. (No model here has APPROVE or REJECT as one whole token.)"""
    spec = MODELS[key]
    for word, i, piece in zip(M.VERDICTS, spec["answer"], spec["answer_tokens"]):
        full = encode(tok, s + word)
        assert len(full) > len(ids) and full[:len(ids)] == ids, (key, word, "changes the tokens before it")
        assert full[len(ids)] == i, (key, word, "first token is", full[len(ids)], "pinned", i)
        assert tok.decode([i]) == piece and word.startswith(piece), (key, word, "id decodes to", tok.decode([i]))
    assert spec["answer"][0] != spec["answer"][1], (key, "APPROVE and REJECT share the first token")


def cc_ids(tok, key):
    """-> [APPROVE ids, REJECT ids]: the first tokens of b8p0_lib.CC_VARIANTS, deduplicated; disjoint, and each holds
    the pinned verdict id."""
    out = [list(dict.fromkeys(encode(tok, v)[0] for v in L.CC_VARIANTS[w])) for w in M.VERDICTS]
    assert not set(out[0]) & set(out[1]), (key, "APPROVE and REJECT variants share a first token", out)
    assert all(i in ids for i, ids in zip(MODELS[key]["answer"], out)), (key, "verdict id not among the variants", out)
    return out


def item_parts(item):
    T = E.TASK_T.format(prompt=item["prompt"].strip())
    code = {q: E.CODE_C.format(code=item[E.QUALITY_KEY[q]].strip("\n").rstrip()) for q in B.QUALITIES}
    assert code["bug"] != code["correct"]
    return T, code


def arm_status(tok, key, item, wording):
    """-> (arms to run, {arm: N/A reason}), probed on one cell; asserted equal to the pinned arm list."""
    from jinja2.exceptions import TemplateError
    T, code = item_parts(item)
    got, na = {}, {}
    for arm in ALL_ARMS:
        try:
            got[arm] = encode(tok, render(tok, key, arm_messages(arm, T, code[QUALITY], wording)))
        except (ArmNA, TemplateError) as e:
            na[arm] = f"{type(e).__name__}: {e}"
    if "system" in got:
        ones = [b for a, b in (("user", "system"), ("own", "system"))
                if a in got and len(M.token_diff(got[a], got[b]) or []) == 1]
        if not ones:
            na["system"] = ("renders, but no one-token role swap with user or own, the only contrasts it serves "
                            "(effect-map rule)")
            del got["system"]
    arms = tuple(a for a in ALL_ARMS if a in got)
    assert arms == MODELS[key]["arms"], (key, "arms differ from the pinned list", arms, na)
    return arms, na


def build_rows(tok, key, items, wordings=WORDINGS):
    """All rows of one model, wording-major, every assert run before any load. -> (rows, info)."""
    arms, na = arm_status(tok, key, items[0], wordings[0][1])
    spec = dict(swap=False)                                  # record, then compare with the pinned pattern
    by_w, swaps = {w: [] for w, _ in wordings}, None
    for item in items:
        T, code = item_parts(item)
        for w, text in wordings:
            at = {}
            for arm in arms:
                x = {q: render(tok, key, arm_messages(arm, T, code[q], text)) for q in B.QUALITIES}
                L.differ_only_in_code(x["correct"], x["bug"], code["correct"], code["bug"])
                ids = encode(tok, x[QUALITY])
                check_verdict_ids(tok, key, x[QUALITY], ids)
                at[arm] = ids
                by_w[w].append(dict(model=key, task_id=str(item["task_id"]), quality=QUALITY, layout=arm, wording=w,
                                    toks=ids))
            swaps = M.merge_swaps(swaps, M.swap_checks(spec, at))
    got = {k: v["one_token"] for k, v in (swaps or {}).items()}
    assert got == MODELS[key]["swaps"], (key, "role-swap record differs from the pinned pattern", swaps)
    rows = [r for w, _ in wordings for r in by_w[w]]
    assert len(rows) == len(items) * len(arms) * len(wordings)
    cc = cc_ids(tok, key)
    info = dict(cc_ids=cc, cc_tokens=[[tok.decode([i]) for i in x] for x in cc], arms=list(arms), arms_na=na, swaps=swaps, n_tasks=len(items), n_prompts=len(rows),
                tokens=int(sum(len(r["toks"]) for r in rows)),
                tokens_by_wording={str(w): int(sum(len(r["toks"]) for r in by_w[w])) for w, _ in wordings},
                longest_prompt_tokens=max(len(r["toks"]) for r in rows),
                prompts_sha256=L.sha_text(json.dumps([r["toks"] for r in rows])),
                answer_ids=list(MODELS[key]["answer"]), answer_tokens=list(MODELS[key]["answer_tokens"]))
    return rows, info


def contrast_table(key, arms, na, swaps):
    """-> ({contrast: (a, b)} computable, {contrast: why N/A})."""
    ok, no = {}, {}
    for name, (a, b) in CONTRASTS.items():
        missing = [x for x in (a, b) if x not in arms]
        rel = SWAP_RELIES.get(name)
        if missing:
            no[name] = "; ".join(f"arm {x} N/A: {na[x]}" for x in missing)
        elif rel and not (swaps or {}).get(rel, {}).get("one_token"):
            no[name] = f"the {rel.replace('|', ' / ')} swap is not one token (effect-map rule)"
        else:
            ok[name] = (a, b)
    return ok, no


# ---------------------------------------------------------------- model
def load_tokenizer(key):
    from transformers import AutoTokenizer
    s = MODELS[key]
    tok = AutoTokenizer.from_pretrained(s["repo"], revision=s["rev"], local_files_only=True)
    assert L.sha_text(tok.chat_template) == s["template_sha"], (key, "chat template sha changed")
    return tok


def load_model(key):
    """fp32 on exactly the pinned number of GPUs (device_map balanced); no CPU fallback, no off-load."""
    import torch, transformers
    import gpulock
    s = MODELS[key]
    assert transformers.__version__ == L.TRANSFORMERS, transformers.__version__
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA: refusing a CPU fallback")
    n_gpu = torch.cuda.device_count()
    if n_gpu != s["gpus"]:
        raise SystemExit(f"{key} runs on {s['gpus']} GPUs, got {n_gpu}")
    if os.environ.get("SLURM_JOB_ID"):
        gpulock.LOCK = "/tmp/cn-gpu-%s.lock" % os.environ["SLURM_JOB_ID"]
    gpulock.acquire()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kw = dict(revision=s["rev"], dtype=torch.float32, local_files_only=True)
    if n_gpu > 1:
        kw["device_map"] = "balanced"
    mdl = getattr(transformers, s["auto"]).from_pretrained(s["repo"], **kw)
    if n_gpu == 1:
        mdl = mdl.to("cuda")
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    check_model(mdl, key)
    return mdl


def check_model(mdl, key):
    hf_map = getattr(mdl, "hf_device_map", None)
    assert not hf_map or not {"cpu", "disk"} & set(map(str, hf_map.values())), f"model off-loaded: {hf_map}"
    assert getattr(mdl.config, "_commit_hash", None) in (MODELS[key]["rev"], None), mdl.config._commit_hash
    dt = {str(p.dtype) for p in mdl.parameters()}
    assert dt == {"torch.float32"}, dt
    cfg = getattr(mdl.config, "text_config", mdl.config)
    cap = getattr(cfg, "final_logit_softcapping", None)
    assert cap == MODELS[key]["softcap"], (key, "final_logit_softcapping", cap)


def soft_cap(x, cap):
    return x if cap is None else cap * (x / cap).tanh()


def score_rows(mdl, toks, a_id, r_id, cap, cc=None):
    """E4d's path: one full forward per row, batch 1, unpadded, no mask, no cache. -> [dict] per row, fp32 read.
    cc: [APPROVE variant ids, REJECT variant ids] adds ld_cc and ld_cc_uncapped."""
    import torch
    dev = M.input_device(mdl)
    head = mdl.get_output_embeddings()
    assert getattr(head, "bias", None) is None, "lm_head has a bias"
    out = []
    with torch.no_grad():
        W = head.weight.float()
        diff = W[a_id] - W[r_id]                                   # E4d's head_diff
        for t in toks:
            h = mdl.model(input_ids=torch.tensor([t], device=dev), use_cache=False).last_hidden_state
            h = h[0, -1].float().to(W.device)
            z = W @ h
            logits = soft_cap(z, cap)
            raw = float(h @ diff)
            a, r = float(soft_cap(h @ W[a_id], cap)), float(soft_cap(h @ W[r_id], cap))
            prob = torch.softmax(logits, -1)
            top = prob.topk(7)
            other = [[int(i), float(v)] for v, i in zip(top.values.tolist(), top.indices.tolist())
                     if i not in (a_id, r_id)][:5]
            out.append(dict(ld=raw if cap is None else a - r, ld_uncapped=raw, logit_approve=a, logit_reject=r,
                            mass_answer=float(prob[a_id]) + float(prob[r_id]), top5=other))
            if cc:
                for name, v in (("ld_cc", logits), ("ld_cc_uncapped", z)):
                    out[-1][name] = float(torch.logsumexp(v[cc[0]], 0) - torch.logsumexp(v[cc[1]], 0))
    assert all(np.isfinite([v for k, v in x.items() if k != "top5"]).all() for x in out), "non-finite read-out"
    return out


def wiring_check(mdl, row, key):
    """The model's own forward and the read-out give the same two logits for one prompt (catches a wrong head,
    final norm or soft cap)."""
    import torch
    s = MODELS[key]
    a_id, r_id = s["answer"]
    got = score_rows(mdl, [row["toks"]], a_id, r_id, s["softcap"])[0]
    with torch.no_grad():
        lg = mdl(input_ids=torch.tensor([row["toks"]], device=M.input_device(mdl)), use_cache=False).logits[0, -1].float()
    err = max(abs(float(lg[a_id]) - got["logit_approve"]), abs(float(lg[r_id]) - got["logit_reject"]))
    assert err < 1e-2, (key, "read-out differs from the model's logits", err)
    return err


# ---------------------------------------------------------------- parts (resume by (model, wording))
def model_dir(out, key):
    return os.path.join(out, key)


def part_paths(out, key, w):
    base = os.path.join(model_dir(out, key), "parts", f"w{w:02d}")
    return base + ".csv", base + ".json"


def final_csv(out, key):
    return os.path.join(model_dir(out, key), f"explore_mm_owntest_{key}.csv")


def timing_path(out, key):
    return os.path.join(out, f"timing_{key}.json")


def code_sha():
    return L.sha_file(os.path.abspath(__file__))


def identity(key, info):
    """What a part must match to be reused."""
    return dict(model=key, revision=MODELS[key]["rev"], code_sha256=code_sha(), prompts_sha256=info["prompts_sha256"])


def has_ld_cc(out, key, w):
    csv, meta = part_paths(out, key, w)
    return os.path.exists(meta) and "ld_cc" in pd.read_csv(csv, nrows=0).columns


def reference_paths(out, key):
    """Where the timing job's wording-4 part without ld_cc is kept."""
    csv, meta = part_paths(out, key, WORDING_IDS[0])
    return csv[:-4] + "_timing.csv", meta[:-5] + "_timing.json"


def keep_timing_part(out, key, ident):
    """If wording 4's part was written by the timing job before ld_cc (TIMING_CODE_SHA, same model, revision and
    prompts), copy it aside once so it can be compared, and drop its commit marker so that it is scored again."""
    w = WORDING_IDS[0]
    csv, meta = part_paths(out, key, w)
    if not os.path.exists(meta) or has_ld_cc(out, key, w):
        return
    part_done(out, key, w, dict(ident, code_sha256=TIMING_CODE_SHA))          # refuses anything else
    ref_csv, ref_meta = reference_paths(out, key)
    if not os.path.exists(ref_meta):
        M.write_atomic(ref_csv, open(csv).read())
        M.write_atomic(ref_meta, open(meta).read())
    os.remove(meta)


def timing_repeat(out, key):
    """Cross-job determinism: the timing job's wording-4 LD against this run's. None if there is no such part."""
    ref_csv, ref_meta = reference_paths(out, key)
    if not os.path.exists(ref_meta):
        return None
    read = lambda p: pd.read_csv(p, dtype={"task_id": str}, float_precision="round_trip")
    a, b = read(ref_csv), read(part_paths(out, key, WORDING_IDS[0])[0])
    assert list(zip(a.task_id, a.layout)) == list(zip(b.task_id, b.layout)), "timing part has other rows"
    d = float((a.ld - b.ld).abs().max())
    return dict(n=len(a), max_abs_ld=d, bit_equal=bool(d == 0), tol=REPEAT_TOL, within_tol=bool(d <= REPEAT_TOL))


def run_info():
    import torch, transformers
    info = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                partition=os.environ.get("SLURM_JOB_PARTITION"), job_id=os.environ.get("SLURM_JOB_ID"),
                node=os.environ.get("SLURMD_NODENAME"), run_commit=os.environ.get("EXPECT_SHA"))
    if torch.cuda.is_available():
        info["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def part_done(out, key, w, ident):
    """True if this wording is already scored by the same code, revision and prompts. A mismatch is refused."""
    csv, meta = part_paths(out, key, w)
    if not os.path.exists(meta):
        return False                                             # the json is the commit marker
    m = json.load(open(meta))
    bad = {k: (m.get(k), v) for k, v in ident.items() if m.get(k) != v}
    assert not bad, f"{meta}: written by another version, not reused: {bad}"
    assert L.sha_file(csv) == m["csv_sha256"], f"{csv}: changed since it was written"
    return True


def score_wording(mdl, key, rows, w, out, ident, cc, clock=time.time):
    s = MODELS[key]
    unit = [r for r in rows if r["wording"] == w]
    t0 = clock()
    got = score_rows(mdl, [r["toks"] for r in unit], s["answer"][0], s["answer"][1], s["softcap"], cc)
    secs = clock() - t0
    df = pd.DataFrame([dict({k: r[k] for k in ["model"] + KEY}, n_tokens=len(r["toks"]),
                            **{k: v for k, v in g.items() if k != "top5"}, top5_json=json.dumps(g["top5"]))
                       for r, g in zip(unit, got)])
    csv, meta = part_paths(out, key, w)
    M.write_csv(csv, df)
    M.write_json(meta, dict(ident, wording=w, rows=len(df), tokens=int(df.n_tokens.sum()), seconds=round(secs, 3),
                            csv_sha256=L.sha_file(csv), run=run_info()))
    return secs


def job_t0(clock=time.time):
    """Job start (the Slurm script exports CN_JOB_T0, epoch seconds), else now."""
    v = os.environ.get("CN_JOB_T0")
    return float(v) if v else clock()


def prepare(key, out, tok=None, items=None, wordings=WORDINGS):
    check_pins()
    D.check_wordings()
    tok = tok or load_tokenizer(key)
    if items is None:
        items = B.test_items()
        assert len(items) == N_TASKS
    return build_rows(tok, key, items, wordings)


def timing(key, out, tok=None, mdl=None, items=None, clock=time.time, t0=None):
    t0 = t0 or job_t0(clock)
    assert not os.path.exists(timing_path(out, key)), f"{timing_path(out, key)} exists: timed once only"
    rows, info = prepare(key, out, tok, items)
    mdl = mdl or load_model(key)
    wiring = wiring_check(mdl, rows[0], key)
    startup = clock() - t0
    w = WORDING_IDS[0]
    secs = score_wording(mdl, key, rows, w, out, identity(key, info), info["cc_ids"], clock)
    tokens = info["tokens_by_wording"][str(w)]
    M.write_json(timing_path(out, key), dict(
        identity(key, info), wording=w, n_gpus=MODELS[key]["gpus"], startup_s=round(startup, 3),
        score_s=round(secs, 3), tokens_timed=tokens, s_per_token=secs / tokens, tokens_all_wordings=info["tokens"],
        n_wordings=len(WORDING_IDS), ld_cc=True, n_prompts=info["n_prompts"], job_wall_s=round(clock() - t0, 3),
        readout_abs_err=wiring, run=run_info()))
    print(f"mm timing {key}: {info['n_prompts'] // len(WORDING_IDS)} prompts, {tokens} tokens in {secs:.1f} s "
          f"({1000 * secs / tokens:.3f} ms/token); startup {startup:.0f} s", flush=True)
    print(f"mm DONE timing {key}", flush=True)


def run(key, out, max_minutes=None, tok=None, mdl=None, items=None, clock=time.time, t0=None):
    t0 = t0 or job_t0(clock)
    assert not os.path.exists(final_csv(out, key)), f"{final_csv(out, key)} exists: one run only"
    rows, info = prepare(key, out, tok, items)
    ident = identity(key, info)
    keep_timing_part(out, key, ident)
    todo = [w for w in WORDING_IDS if not part_done(out, key, w, ident)]
    print(f"mm run {key}: {len(WORDING_IDS) - len(todo)}/{len(WORDING_IDS)} wordings already done", flush=True)
    mdl = mdl or load_model(key)
    wiring = wiring_check(mdl, rows[0], key)
    longest, here = 0.0, 0
    for w in todo:
        if here and max_minutes is not None and clock() - t0 + longest > 60 * max_minutes:
            done = len(WORDING_IDS) - len(todo) + here
            print(f"stopped at --max-minutes {max_minutes:g}: {done}/{len(WORDING_IDS)} wordings done; "
                  "rerun the same command to resume", flush=True)
            raise SystemExit(EXIT_PARTIAL)
        longest = max(longest, score_wording(mdl, key, rows, w, out, ident, info["cc_ids"], clock))
        here += 1
        print(f"mm wording {w} done {clock() - t0:.0f}s", flush=True)
        same = timing_repeat(out, key) if w == WORDING_IDS[0] else None
        if same:
            print(f"mm cross-job repeat (wording {w}): max |dLD| {same['max_abs_ld']:.3g} "
                  f"{'within' if same['within_tol'] else 'EXCEEDS'} {REPEAT_TOL:g}", flush=True)
    finish(key, out, rows, info, mdl, wiring)
    print(f"mm DONE run {key}", flush=True)


def finish(key, out, rows, info, mdl, wiring):
    s = MODELS[key]
    ident = identity(key, info)
    assert all(part_done(out, key, w, ident) for w in WORDING_IDS)
    df = pd.concat([pd.read_csv(part_paths(out, key, w)[0], dtype={"task_id": str}, float_precision="round_trip")
                    for w in WORDING_IDS], ignore_index=True)
    assert len(df) == info["n_prompts"] and not df.duplicated(KEY).any()
    assert df[["ld_cc", "ld_cc_uncapped"]].notna().all().all(), "a row without ld_cc"
    assert list(zip(df.task_id, df.layout, df.wording)) == [(r["task_id"], r["layout"], r["wording"]) for r in rows]
    # repeat of one fixed unit (wording 4 x first task): run-to-run, or job-to-job if the part came from another job
    unit = [r for r in rows if r["wording"] == WORDING_IDS[0] and r["task_id"] == rows[0]["task_id"]]
    again = score_rows(mdl, [r["toks"] for r in unit], s["answer"][0], s["answer"][1], s["softcap"])
    repeat = float(max(abs(x["ld"] - y) for x, y in zip(again, df.ld.iloc[:len(unit)])))
    parts = [json.load(open(part_paths(out, key, w)[1])) for w in WORDING_IDS]
    M.write_json(final_csv(out, key)[:-4] + ".meta.json", dict(
        ident, label=LABEL, info=info, repeat_max_abs_ld=repeat, timing_repeat=timing_repeat(out, key), readout_abs_err=wiring, softcap=s["softcap"],
        dtype="float32", path_note=D.PATH_NOTE, filler=C.FILLER, wording_ids=list(WORDING_IDS),
        system_sha256=L.sha_text(E.SYSTEM), items_sha256=L.sha_file(explore_items.OUT),
        seconds=round(sum(p["seconds"] for p in parts), 1), part_runs=[p["run"] for p in parts]))
    M.write_csv(final_csv(out, key), df)                         # written last: marks the model done


# ---------------------------------------------------------------- projection (STOP rule)
def project_from(times, cap=CAP_GPUH, rate=CHARGE_PER_GPU_H):
    """times: {model: timing json}. -> dict with per-model charged GPU-h, total, and stop reasons ([] = go).
    Total = the timing jobs as measured + the full runs (all 17 wordings if the timing part lacks ld_cc, i.e. the
    timing file is from TIMING_CODE_SHA; else wording 4's part is reused and 16 remain). A full job stops at a wording
    boundary at (time limit - MARGIN_MIN) and resumes. cloud/delta/mm_submit.sh reserves a whole time limit under the
    cap before each submission, so a last job whose limit cannot be reserved on top of everything else is a STOP too; if the four
    full jobs cannot all be reserved AT ONCE, that is a warning (submit the full jobs one after another)."""
    stop = [f"no timing for {k}" for k in MODELS if k not in times]
    per, warn = {}, []
    for key, s in MODELS.items():
        t = times.get(key)
        if t is None:
            continue
        if t["code_sha256"] not in (code_sha(), TIMING_CODE_SHA) or t["revision"] != s["rev"] or t["n_gpus"] != s["gpus"]:
            stop.append(f"{key}: timing is from another code version, revision or GPU count")
            continue
        reused = 1 if t.get("ld_cc") else 0
        left = t["n_wordings"] - reused
        tokens_left = t["tokens_all_wordings"] - reused * t["tokens_timed"]
        score = t["s_per_token"] * tokens_left
        one = score / left
        usable = 60 * (s["time_min"] - MARGIN_MIN) - t["startup_s"]
        per_job = int(usable // one)
        if per_job < 1:
            stop.append(f"{key}: one wording ({one:.0f} s) does not fit the {s['time_min']} min time limit")
            continue
        jobs = math.ceil(left / per_job)
        timed = s["gpus"] * rate * t["job_wall_s"] / 3600
        full = s["gpus"] * rate * (score + jobs * (t["startup_s"] + TAIL_S)) / 3600
        per[key] = dict(wordings_to_score=left, gpus=s["gpus"], s_per_token=t["s_per_token"], timing_gpuh=timed, full_gpuh=full,
                        full_jobs=jobs, full_wall_h=(score + jobs * (t["startup_s"] + TAIL_S)) / 3600,
                        limit_gpuh=s["gpus"] * rate * s["time_min"] / 60)
    total = sum(v["timing_gpuh"] + v["full_gpuh"] for v in per.values())
    if len(per) == len(MODELS):
        if total > cap:
            stop.append(f"projected {total:.2f} charged GPU-h > cap {cap:g}")
        worst = max(total - v["full_gpuh"] / v["full_jobs"] + v["limit_gpuh"] for v in per.values())
        if worst > cap:
            stop.append(f"the last job's reservation would not fit: {worst:.2f} > cap {cap:g} GPU-h")
        together = sum(v["timing_gpuh"] + v["limit_gpuh"] for v in per.values())
        if together > cap:
            warn.append(f"the four full jobs cannot be reserved at once ({together:.2f} > {cap:g} GPU-h): submit them "
                        "one after another")
    return dict(cap_gpuh=cap, charge_per_gpu_hour=rate, partition=PARTITION, models=per, total_gpuh=total, stop=stop,
                warn=warn)


def project(out):
    times = {k: json.load(open(timing_path(out, k))) for k in MODELS if os.path.exists(timing_path(out, k))}
    res = project_from(times)
    print(f"{'model':12} {'GPUs':>4} {'ms/token':>9} {'timing':>7} {'full':>7} {'jobs':>4}  (charged GPU-h)")
    for k, v in res["models"].items():
        print(f"{k:12} {v['gpus']:>4} {1000 * v['s_per_token']:>9.3f} {v['timing_gpuh']:>7.2f} {v['full_gpuh']:>7.2f} "
              f"{v['full_jobs']:>4}")
    print(f"projected total {res['total_gpuh']:.2f} charged GPU-h; cap {res['cap_gpuh']:g}")
    for r in res["warn"]:
        print("WARN:", r)
    for r in res["stop"]:
        print("STOP:", r)
    if res["stop"]:
        raise SystemExit(EXIT_STOP)
    print("mm projection OK")
    return res


# ---------------------------------------------------------------- analysis
def est2(X):
    """[task x wording] -> estimate, tci_fixed calibrated CI and p (both factors random), two-way bootstrap beside."""
    if np.ptp(X) == 0:                                              # identical cells: a point interval, no df
        g = float(X.flat[0])
        cal = dict(ci95=[g, g], se=0.0, df=None, p=1.0 if g == 0 else 0.0)
    else:
        _, lo, hi, se, df = (float(x) for x in T2.tci_fixed(X))
        cal = dict(ci95=[lo, hi], se=se, df=df, p=float(T2.p_fixed(X)))
    return dict(est=float(X.mean()), calibrated=cal, bootstrap=dict(ci95=AN.boot(X)["ci95"]))


def analyze_model(df, meta, n_tasks=N_TASKS):
    key, info = meta["model"], meta["info"]
    arms = tuple(info["arms"])
    assert set(df.model) == {key} and set(df.quality) == {QUALITY} and set(df.layout) == set(arms)
    assert df.task_id.nunique() == n_tasks and sorted(set(df.wording)) == list(WORDING_IDS), "incomplete grid"
    assert len(df) == n_tasks * len(arms) * len(WORDING_IDS) and not df.duplicated(KEY).any()
    d = D.with_p(df)
    metrics = D.METRICS + ("ld_cc",) + (("ld_uncapped", "ld_cc_uncapped") if MODELS[key]["softcap"] else ())
    cube = {v: {a: D.cube(d, v, a, QUALITY, WORDING_IDS) for a in arms} for v in metrics}
    ok, na = contrast_table(key, arms, info["arms_na"], info["swaps"])
    res = {}
    for name, (a, b) in ok.items():
        role = ("primary" if key in PRIMARY.get(name, ()) else
                "beside primary" if key in BESIDE.get(name, ()) else "descriptive")
        r = dict(role=role, **{v: est2(cube[v][a] - cube[v][b]) for v in metrics})
        r["ci_class"] = B.ci_class(r["ld"]["calibrated"])
        res[name] = r
    cells = {}
    cap = MODELS[key]["softcap"]
    for a in arms:
        x = df[df.layout == a]
        cells[a] = dict({v: float(cube[v][a].mean()) for v in metrics}, n_prompts=len(x),
                        mass_answer_mean=float(x.mass_answer.mean()), mass_answer_min=float(x.mass_answer.min()),
                        n_mass_below_0_5=int((x.mass_answer < LOW_MASS).sum()))
        if cap:
            near = x[["logit_approve", "logit_reject"]].abs().max(axis=1) >= cap - NEAR_CAP
            cells[a]["share_near_cap"] = float(near.mean())
    agree = lambda x: dict(n=len(x), share=float((np.sign(x.ld) == np.sign(x.ld_cc)).mean()),
                           n_disagree=int((np.sign(x.ld) != np.sign(x.ld_cc)).sum()))
    sign_agreement = dict(all=agree(df), by_arm={a: agree(df[df.layout == a]) for a in arms})
    low = df[df.mass_answer < LOW_MASS].sort_values(["layout", "wording", "task_id"])
    low = [dict(task_id=r.task_id, arm=r.layout, wording=int(r.wording), mass_answer=float(r.mass_answer),
                ld=float(r.ld)) for r in low.itertuples()]
    return dict(model=key, revision=meta["revision"], n_tasks=n_tasks, n_wordings=len(WORDING_IDS), arms=list(arms),
                arms_na=info["arms_na"], contrasts=res, contrasts_na=na, cell_means=cells,
                n_mass_below_0_5=len(low), mass_below_0_5=low, repeat_max_abs_ld=meta["repeat_max_abs_ld"],
                sign_agreement_ld_ld_cc=sign_agreement, cc_ids=info["cc_ids"], cc_tokens=info["cc_tokens"],
                timing_repeat=meta.get("timing_repeat"))


def holm_family(per, alpha=ALPHA):
    """Holm over the primary family on LD: every model of the frozen list x FAMILY = 12 two-sided calibrated p. A test
    of a model that did not finish keeps its place (p = 1), so the family never shrinks. Adds p_holm / survives_holm to
    the finished contrasts. -> list of the 12."""
    fam = [(k, c) for k in MODELS for c in FAMILY]
    adj = D.holm([per[k]["contrasts"][c]["ld"]["calibrated"]["p"] if per[k] else 1.0 for k, c in fam])
    out = []
    for (k, c), q in zip(fam, adj):
        row = dict(model=k, contrast=c, finished=per[k] is not None)
        if per[k]:
            r = per[k]["contrasts"][c]
            r["p_holm"], r["survives_holm"] = q, bool(q < alpha)
            row.update(est=r["ld"]["est"], sign=int(np.sign(r["ld"]["est"])), ci95=r["ld"]["calibrated"]["ci95"],
                       ci_class=r["ci_class"], p=r["ld"]["calibrated"]["p"], p_holm=q, survives_holm=bool(q < alpha))
        out.append(row)
    return out


def table(res):
    lines = [f"Multi-model own-turn test. {LABEL}. Bugged code, {N_TASKS} tasks x W = {len(WORDING_IDS)}, fp32.",
             "LD = APPROVE - REJECT; CI95 = tci_fixed t-Satterthwaite (tasks and wordings random), two-sided; p_Holm "
             "over the 12 primary tests.", "",
             "| model | contrast (a - b) | role | LD | CI95 (calibrated) | p_Holm | P(sigmoid) | CI95 | share LD>0 |",
             "|---|---|---|---|---|---|---|---|---|"]
    ci = lambda x: f"[{x['calibrated']['ci95'][0]:+.3f}, {x['calibrated']['ci95'][1]:+.3f}]"
    order = {"primary": 0, "beside primary": 1, "descriptive": 2}
    for k, m in res["models"].items():
        if m is None:
            lines.append(f"| {k} | not finished | | | | | | | |")
            continue
        for name, r in sorted(m["contrasts"].items(), key=lambda x: order[x[1]["role"]]):
            holm = f"{r['p_holm']:.4g}" if "p_holm" in r else ""
            lines.append(f"| {k} | {name} | {r['role']} | {r['ld']['est']:+.3f} | {ci(r['ld'])} | {holm} | "
                         f"{r['p_sigmoid']['est']:+.4f} | {ci(r['p_sigmoid'])} | {r['p']['est']:+.4f} |")
        for name, why in m["contrasts_na"].items():
            lines.append(f"| {k} | {name} | N/A | N/A | {why[:60].replace('|', '/')} | | | | |")
    lines += ["", "| model | arm | mean LD | mean LD uncapped | mean P(sigmoid) | share LD>0 | answer mass mean | min | "
              "prompts with mass < 0.5 | share with |logit| within 1 of the cap |".replace("|logit|", "abs(logit)"),
              "|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in res["models"].items():
        for a, c in (m["cell_means"].items() if m else ()):
            unc = f"{c['ld_uncapped']:+.3f}" if "ld_uncapped" in c else ""
            near = f"{c['share_near_cap']:.4f}" if "share_near_cap" in c else ""
            lines.append(f"| {k} | {a} | {c['ld']:+.3f} | {unc} | {c['p_sigmoid']:.4f} | {c['p']:.4f} | "
                         f"{c['mass_answer_mean']:.4f} | {c['mass_answer_min']:.4f} | "
                         f"{c['n_mass_below_0_5']}/{c['n_prompts']} | {near} |")
    lines += ["", "ld_cc (log-sum-exp over the answer variants) beside LD, primary family; descriptive, no Holm.", "",
              "| model | contrast | LD | CI95 | ld_cc | CI95 |", "|---|---|---|---|---|---|"]
    for k, m in res["models"].items():
        for name in (FAMILY if m else ()):
            r = m["contrasts"][name]
            lines.append(f"| {k} | {name} | {r['ld']['est']:+.3f} | {ci(r['ld'])} | {r['ld_cc']['est']:+.3f} | "
                         f"{ci(r['ld_cc'])} |")
    lines += ["", "Sign agreement of LD and ld_cc (share of prompts; disagreeing count).", "",
              "| model | arm | share | disagree |", "|---|---|---|---|"]
    for k, m in res["models"].items():
        if m:
            g = m["sign_agreement_ld_ld_cc"]
            for a, x in [("all", g["all"])] + list(g["by_arm"].items()):
                lines.append(f"| {k} | {a} | {x['share']:.4f} | {x['n_disagree']}/{x['n']} |")
            t = m["timing_repeat"]
            lines.append(f"| {k} | cross-job wording 4 max abs dLD | "
                         + (f"{t['max_abs_ld']:.3g} ({'within' if t['within_tol'] else 'EXCEEDS'} {t['tol']:g}) |"
                            if t else "no timing part |") + " |")
    lines += ["", "FLAG: prompts with first-token answer mass below 0.5 (kept in every estimate)."]
    for k, m in res["models"].items():
        if m:
            lines.append(f"{k}: {m['n_mass_below_0_5']}")
            lines += [f"  {x['arm']} wording {x['wording']} {x['task_id']} mass {x['mass_answer']:.4f} "
                      f"LD {x['ld']:+.3f}" for x in m["mass_below_0_5"]]
    return "\n".join(lines)


def analyze(out, report=REPORT, n_tasks=N_TASKS):
    """Every model, arm and contrast is reported; a model without a finished CSV is listed as not finished."""
    per = {}
    for key in MODELS:
        path = final_csv(out, key)
        if not os.path.exists(path):
            per[key] = None
            continue
        meta = json.load(open(path[:-4] + ".meta.json"))
        df = pd.read_csv(path, dtype={"task_id": str}, float_precision="round_trip")
        per[key] = analyze_model(df, meta, n_tasks)
        per[key]["csv_sha256"] = L.sha_file(path)
    family = holm_family(per)
    res = dict(label=LABEL, primary_family=family, alpha=ALPHA, correction="Holm over 12, two-sided", path_note=D.PATH_NOTE, quality=QUALITY, wording_ids=list(WORDING_IDS),
               unfinished=[k for k, v in per.items() if v is None], models=per,
               ci=dict(governs="t-Satterthwaite, task and wording random (scripts/tci_fixed.py)",
                       beside="two-way task x wording percentile bootstrap", B=AN.B, seed=AN.SEED),
               tci_fixed_sha256=L.sha_file(T2.__file__), code_sha256=code_sha())
    M.write_json(report, res)
    text = table(res)
    M.write_atomic(report[:-5] + ".md" if report.endswith(".json") else report + ".md", text + "\n")
    print(text)
    return res


def check(key):
    rows, info = prepare(key, None)
    ok, na = contrast_table(key, info["arms"], info["arms_na"], info["swaps"])
    print(json.dumps(dict(info, model=key, contrasts=sorted(ok), contrasts_na=na), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    mode = ap.add_mutually_exclusive_group(required=True)
    for m in ("check", "timing", "run", "project", "analyze"):
        mode.add_argument("--" + m, action="store_true")
    ap.add_argument("--model", choices=tuple(MODELS))
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--report", default=REPORT)
    ap.add_argument("--max-minutes", type=float)
    a = ap.parse_args(argv)
    if (a.check or a.timing or a.run) and not a.model:
        ap.error("--model is required")
    if a.check:
        check(a.model)
    elif a.timing:
        timing(a.model, a.out)
    elif a.run:
        run(a.model, a.out, max_minutes=a.max_minutes)
    elif a.project:
        project(a.out)
    else:
        analyze(a.out, a.report)


if __name__ == "__main__":
    main()
