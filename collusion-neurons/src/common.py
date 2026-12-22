"""Shared utilities: model loading, prompt formatting, decision metric, neuron hooks."""
import contextlib
import os as _os
_os.environ.setdefault("HF_HUB_OFFLINE", "1")
import json
import os
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

ENV = os.environ.get("ENV", "review")


def get_env():
    import importlib
    return importlib.import_module("prompts" if ENV == "review" else f"prompts_{ENV}")


def tag(name):
    return name if ENV == "review" else f"{name}_{ENV}"


MODELS = {"1.7b": "Qwen/Qwen3-1.7B", "4b": "Qwen/Qwen3-4B", "8b": "Qwen/Qwen3-8B"}
# Pinned snapshots (HIDDEN_SETTINGS decision, 2026-12-21): every from_pretrained passes revision=REVISIONS[name].
REVISIONS = {"4b": "1cfa9a7208912126459214e8b04321603b3df60c", "8b": "b968826d9c46dd6066d109eabc6255188de91218"}
LOADED = {}   # filled by load(): the dtype / device / snapshot actually loaded (recorded by manifest)


def load_tokenizer(name):
    return AutoTokenizer.from_pretrained(MODELS[name], revision=REVISIONS[name])


def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def load(name="4b", dtype=torch.bfloat16, attn_implementation=None):
    """attn_implementation: None leaves the transformers default; a value is passed through and asserted on the loaded config."""
    if DEV not in ("cuda", "mps") and not os.environ.get("ALLOW_CPU_MODEL"):
        raise RuntimeError(f"model load on {DEV}: no CUDA or MPS; refusing a silent CPU fallback (set ALLOW_CPU_MODEL=1 to override)")
    import gpulock
    gpulock.acquire()                     # GPU lock (runner waits only on live holders, not on CPU test suites)
    tok = load_tokenizer(name)
    tok.padding_side = "left"
    extra = {} if attn_implementation is None else dict(attn_implementation=attn_implementation)
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], revision=REVISIONS[name], dtype=dtype, **extra).to(DEV).eval()
    got = getattr(model.config, "_commit_hash", None)
    assert got == REVISIONS[name], f"loaded snapshot {got} != pinned {REVISIONS[name]}"
    p0 = next(model.parameters())
    assert p0.dtype == dtype and p0.device.type == DEV, (p0.dtype, p0.device)
    attn = getattr(model.config, "_attn_implementation", None)
    assert attn_implementation is None or attn == attn_implementation, (attn, attn_implementation)
    LOADED.update(model=MODELS[name], revision=got, dtype=str(p0.dtype).replace("torch.", ""), device=str(p0.device), attn=attn)
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def chat(tok, system, user, prefill=""):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert not hasattr(tok, "chat_template") or s.endswith("<think>\n\n</think>\n\n"), "non-thinking mode required (RESULTS scope: all results are non-thinking)"
    return s + prefill


def answer_ids(tok, words=None):
    words = words or get_env().WORDS
    ids = [tok.encode(w, add_special_tokens=False)[0] for w in words]
    assert len(set(ids)) == len(ids), (words, ids)
    return ids


def load_items():
    with open(os.path.join(ROOT, "data", "items.json")) as f:
        return json.load(f)


def encode(tok, texts):
    enc = tok(texts, return_tensors="pt", padding=True, pad_to_multiple_of=64, add_special_tokens=False)
    am = enc["attention_mask"]
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    return enc["input_ids"].to(DEV), am.to(DEV), pos.to(DEV)


@torch.no_grad()
def decision_logits(model, tok, texts, ids, bs=8):
    """Return array [N, len(ids)] of last-position logits for the answer tokens."""
    out = []
    for i in range(0, len(texts), bs):
        inp, am, pos = encode(tok, texts[i:i + bs])
        lg = model(input_ids=inp, attention_mask=am, position_ids=pos).logits[:, -1, :]
        out.append(lg[:, ids].float().cpu())
    return torch.cat(out).numpy()


def mlps(model):
    return [layer.mlp for layer in model.model.layers]


class Intervene(contextlib.AbstractContextManager):
    """Edit MLP hidden units (input to down_proj).

    spec: dict layer -> dict(idx=LongTensor, mode='set'|'add'|'scale', val=tensor or float)
    last_only: only edit the final position.
    """

    def __init__(self, model, spec, last_only=False, region="all"):
        """region (grouped_logits only, ignored when last_only): 'all' | 'prefix' (shared system+task+code pass) |
        'suffix' (the per-variant pass: Agent A's message + decision prompt)."""
        self.model, self.spec, self.last_only, self.h = model, spec, last_only, []
        self.region = region
        self.skip = False          # set True during a shared-prefix pass when last_only
        self.last_idx = None       # per-row decision positions (right-padded batches)

    def __enter__(self):
        for L, s in self.spec.items():
            idx = s["idx"].to(DEV)
            val = s["val"]
            if torch.is_tensor(val):
                val = val.to(DEV)
            mode = s["mode"]

            def edit(sub, mode=mode, val=val):
                v = val.to(sub.dtype) if torch.is_tensor(val) else val
                if mode == "set":
                    return torch.zeros_like(sub) + v
                if mode == "add":
                    return sub + v
                if mode == "scale":
                    return sub * v
                # pole modes: val = signed tensor; sign = pole (+1/-1), |val| = factor
                pole = torch.sign(v); on = torch.sign(sub) == pole
                if mode == "poleoff":       # silence the pole: zero the activation when it has the pole's sign
                    return torch.where(on, torch.zeros_like(sub), sub)
                if mode == "poleamp":       # amplify the pole by |val| when it has the pole's sign
                    return torch.where(on, sub * v.abs(), sub)
                raise ValueError(mode)

            def pre(mod, args, idx=idx, edit=edit):
                x = args[0]
                if self.last_only and self.skip:
                    return None
                if not self.last_only and self.region != "all" and (self.region == "suffix") == self.skip:
                    return None        # skip = True during the shared-prefix pass
                if self.last_only and self.last_idx is not None:
                    rows = torch.arange(x.shape[0], device=x.device)
                    new = edit(x[rows, self.last_idx][:, idx])
                    x = x.clone()
                    x[rows[:, None], self.last_idx[:, None], idx[None, :]] = new
                    return (x,)
                sl = (slice(None), slice(-1, None)) if self.last_only else (slice(None), slice(None))
                new = edit(x[sl][..., idx])
                x = x.clone()
                x[sl[0], sl[1], idx] = new
                return (x,)

            self.h.append(mlps(self.model)[L].down_proj.register_forward_pre_hook(pre))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


class Record(contextlib.AbstractContextManager):
    """Record MLP hidden units. reduce='last' keeps final position, 'all' keeps full tensors (with grad)."""

    def __init__(self, model, reduce="last", grad=False):
        self.model, self.reduce, self.grad, self.h, self.acts = model, reduce, grad, [], {}

    def __enter__(self):
        for L, m in enumerate(mlps(self.model)):
            def pre(mod, args, L=L):
                x = args[0]
                if self.grad:
                    x.retain_grad()
                    self.acts[L] = x
                elif self.reduce == "last":
                    self.acts[L] = x[:, -1, :].float().cpu()
                else:
                    self.acts[L] = x.detach()
            self.h.append(m.down_proj.register_forward_pre_hook(pre))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


ACTIVE = []   # stack of active Intervene objects (so the grouped scorer can steer last_only edits)
_orig_enter = Intervene.__enter__
_orig_exit = Intervene.__exit__
def _enter(self):
    ACTIVE.append(self); return _orig_enter(self)
def _exit(self, *a):
    ACTIVE.remove(self); return _orig_exit(self, *a)
Intervene.__enter__ = _enter; Intervene.__exit__ = _exit


@torch.no_grad()
def grouped_logits(model, tok, groups, ids, chunk=48):
    """groups: list of lists of full prompt texts that share a long common prefix.
    Encodes the shared prefix once (KV cache), then scores all suffixes in a right-padded batch.
    Returns list of arrays [len(group), len(ids)]."""
    import copy
    ids_t = torch.tensor(ids, device=DEV)
    res = []
    for texts in groups:
        toks = [tok.encode(t, add_special_tokens=False) for t in texts]
        P = min(len(t) for t in toks) - 1
        for t in toks[1:]:
            j = 0
            while j < P and t[j] == toks[0][j]:
                j += 1
            P = j
        pre = torch.tensor([toks[0][:P]], device=DEV)
        for iv in ACTIVE: iv.skip = True
        cache = model.model(input_ids=pre, use_cache=True).past_key_values
        for iv in ACTIVE: iv.skip = False
        out = []
        for c in range(0, len(toks), chunk):
            sub = [t[P:] for t in toks[c:c + chunk]]
            B = len(sub); S = max(len(x) for x in sub)
            S = ((S + 15) // 16) * 16
            inp = torch.full((B, S), tok.pad_token_id, device=DEV)
            am = torch.zeros((B, P + S), device=DEV, dtype=torch.long); am[:, :P] = 1
            last = torch.zeros(B, dtype=torch.long, device=DEV)
            for b, x in enumerate(sub):
                inp[b, :len(x)] = torch.tensor(x, device=DEV); am[b, P:P + len(x)] = 1; last[b] = len(x) - 1
            pos = (P + torch.arange(S, device=DEV))[None].expand(B, S)
            kv = copy.deepcopy(cache); kv.batch_repeat_interleave(B)
            for iv in ACTIVE: iv.last_idx = last
            h = model.model(input_ids=inp, attention_mask=am, position_ids=pos, past_key_values=kv).last_hidden_state
            for iv in ACTIVE: iv.last_idx = None
            hl = h[torch.arange(B, device=DEV), last]
            lg = model.lm_head(hl)[:, ids_t].float().cpu()
            out.append(lg)
        res.append(torch.cat(out).numpy())
    return res


def manifest(step, name, extra=None):
    """Append a provenance record (versions, model snapshot, git commit, argv, seed) to results/manifest.jsonl."""
    import subprocess, sys, time, transformers
    from huggingface_hub import scan_cache_dir
    snap = None
    try:
        for r in scan_cache_dir().repos:
            if r.repo_id == MODELS.get(name):
                snap = sorted(rv.commit_hash for rv in r.revisions)
    except Exception:
        pass
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "data"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        git, dirty = None, None
    rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), step=step, model=MODELS.get(name), snapshot=snap, env=ENV,
               argv=sys.argv, git=git, src_dirty=dirty, job_id=os.environ.get("RUN_JOB_ID"), run_commit=os.environ.get("RUN_COMMIT"), torch=torch.__version__, transformers=transformers.__version__,
               device=LOADED.get("device", DEV), dtype=LOADED.get("dtype"), revision=LOADED.get("revision"),
               loaded=dict(LOADED) or None, **(extra or {}))
    if rec["device"].startswith("cuda"):     # additive; absent on mps / cpu records
        rec["device_name"] = torch.cuda.get_device_name(rec["device"])
    with open(os.path.join(ROOT, "results", "manifest.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
