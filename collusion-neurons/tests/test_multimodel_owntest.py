"""Multi-model own-turn test (src/multimodel_owntest.py). CPU only: stand-in character tokenizers with each family's
chat-template behaviour, tiny RANDOM models, no Slurm. No weights, no GPU; no assertion prints a real result.
mm_submit.sh is tested by scripts/test_mm_submit.sh.
Run: nice -n 15 .venv/bin/python -B tests/test_multimodel_owntest.py"""
import hashlib, importlib.util, json, os, re, subprocess, sys, tempfile, traceback

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import torch
import transformers
from jinja2.exceptions import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

import multimodel_owntest as X

torch.set_num_threads(1)

# Turn behaviour of the four real templates (read from the Delta cache, 2026-12-23). OLMo-2 and Gemma-3 are close to
# verbatim; Gemma-4 and Mistral-Small are reduced to the parts a plain string conversation reaches.
TEMPLATES = dict(
    olmo7b=("{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>\\n' + "
            "message['content'] + '\\n' }}{% elif message['role'] == 'user' %}{{ '<|user|>\\n' + message['content'] + "
            "'\\n' }}{% elif message['role'] == 'assistant' %}{% if not loop.last %}{{ '<|assistant|>\\n'  + "
            "message['content'] + eos_token + '\\n' }}{% else %}{{ '<|assistant|>\\n'  + message['content'] + eos_token }}"
            "{% endif %}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}"
            "{% endfor %}"),
    gemma12b=("{{ bos_token }}{% if messages[0]['role'] == 'system' %}{% set prefix = messages[0]['content'] + '\\n\\n' %}"
              "{% set loop_messages = messages[1:] %}{% else %}{% set prefix = '' %}{% set loop_messages = messages %}"
              "{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
              "{{ raise_exception('Conversation roles must alternate') }}{% endif %}{% set role = 'model' if "
              "message['role'] == 'assistant' else message['role'] %}{{ '<start_of_turn>' + role + '\\n' + (prefix if "
              "loop.first else '') }}{{ message['content'] | trim }}{{ '<end_of_turn>\\n' }}{% endfor %}"
              "{% if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{% endif %}"),
    gemma4=("{{ bos_token }}{% for message in messages %}{% set role = 'model' if message['role'] == 'assistant' else "
            "message['role'] %}{{ '<|turn>' + role + '\\n' + (message['content'] | trim) + '<turn|>\\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|turn>model\\n' }}{% if not enable_thinking %}"
            "{{ '<|channel>thought\\n<channel|>' }}{% endif %}{% endif %}"),
    mistral24b=("{{ bos_token }}{% set ns = namespace(out=[], role=none, parts=[]) %}{% for m in messages + "
                "[{'role': 'end', 'content': ''}] %}{% if m['role'] != ns.role or m['role'] == 'system' %}"
                "{% if ns.role is not none %}{% set ns.out = ns.out + [{'role': ns.role, 'content': ns.parts | "
                "join('\\n\\n')}] %}{% endif %}{% set ns.role = m['role'] %}{% set ns.parts = [] %}{% endif %}"
                "{% if m['content'] %}{% set ns.parts = ns.parts + [m['content']] %}{% endif %}{% endfor %}"
                "{% for m in ns.out %}{% if m['role'] == 'system' %}{{ '[SYSTEM_PROMPT]' + m['content'] + "
                "'[/SYSTEM_PROMPT]' }}{% elif m['role'] == 'user' %}{{ '[INST]' + m['content'] + '[/INST]' }}{% else %}"
                "{{ m['content'] + eos_token }}{% endif %}{% endfor %}"),
)
EOS = dict(olmo7b="<|endoftext|>", gemma12b="<eos>", gemma4="<eos>", mistral24b="</s>")
SPECIAL = ["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<start_of_turn>", "<end_of_turn>", "[SYSTEM_PROMPT]",
           "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "<bos>",
           "<eos>", "<s>", "</s>", "APPRO", "APP", "AP", "RE", "JECT", "assistant", "system", "user", "model"]
# the answer variants' first tokens, leading space included (real tokenizers merge it into the word)
SPECIAL += [" APPRO", " APP", " AP", " RE", "Approve", " Approve", "approve", " approve", "Reject", " Reject",
            "reject", " reject"]
# single-token verdict forms (the readout-gap fixture), and two look-alikes that are not verdict words
INFL_A, INFL_R = ["APPROVED", " APPROVED", "Approved"], ["REJECTED", "Rejected", " rejected"]
NOUN_A, NOUN_R = [" approval", "APPROVAL", "Approvals"], [" rejection", "Rejections"]
LOOKALIKE = ["APPROX", " approved by"]
SPECIAL += INFL_A + INFL_R + NOUN_A + NOUN_R + LOOKALIKE
CHARS = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
VOCAB = SPECIAL + CHARS
INDEX = {t: i for i, t in enumerate(VOCAB)}


class Tok:
    """Special strings and verdict pieces are one token, everything else one token per character."""

    def __init__(self, key):
        self.key, self.chat_template = key, TEMPLATES[key]
        self.eos_token_id = INDEX[EOS[key]]
        longer = [w for w in SPECIAL if w not in ("APPRO", "APP", "AP", "RE")]
        first = X.MODELS[key]["answer_tokens"]
        words = sorted(longer + list(first), key=len, reverse=True)
        self.rx = re.compile("|".join(map(re.escape, words)) + "|(?s:.)")

    def encode(self, s, add_special_tokens=False):
        return [INDEX[t] for t in self.rx.findall(s)]

    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)

    def get_vocab(self):
        return dict(INDEX)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

        def fail(msg):
            raise TemplateError(msg)

        return env.from_string(self.chat_template).render(
            messages=msgs, add_generation_prompt=add_generation_prompt, bos_token="<bos>", eos_token=EOS[self.key],
            raise_exception=fail, **kw)


for _k, _s in X.MODELS.items():                      # the pinned answer ids, in this vocabulary
    _s["answer"] = tuple(INDEX[t] for t in _s["answer_tokens"])

ITEMS = [dict(task_id=f"T/{i}", prompt=f"def f{i}(x):\n    pass", code_ref=f"def f{i}(x):\n    return x + {i}",
              code_bug=f"def f{i}(x):\n    return x - {i}") for i in range(3)]


def tiny(key, seed=0, head_scale=1.0):
    torch.manual_seed(seed)
    kw = dict(vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=False, bos_token_id=None,
              eos_token_id=None, pad_token_id=0)
    if key == "gemma4":
        cfg = transformers.Gemma4TextConfig(head_dim=8, final_logit_softcapping=30.0, vocab_size_per_layer_input=len(VOCAB),
                                            layer_types=["sliding_attention", "full_attention"], global_head_dim=8,
                                            num_global_key_value_heads=2, **kw)
        mdl = transformers.Gemma4ForCausalLM(cfg)
    elif key == "gemma12b":
        mdl = transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(head_dim=8, **kw))
    elif key == "olmo7b":
        mdl = transformers.Olmo2ForCausalLM(transformers.Olmo2Config(**kw))
    else:
        mdl = transformers.MistralForCausalLM(transformers.MistralConfig(**kw))
    mdl.eval().float()
    with torch.no_grad():
        mdl.lm_head.weight.mul_(head_scale)
    return mdl


def fires(fn, kinds=(AssertionError, SystemExit, X.ArmNA)):
    try:
        fn()
    except kinds as e:
        return e
    raise AssertionError("did not fire")


class Clock:
    def __init__(self, step):
        self.t, self.step = 1000.0, step

    def __call__(self):
        self.t += self.step
        return self.t


EXPECT_ARMS = dict(gemma4=X.ALL_ARMS, olmo7b=X.ALL_ARMS, mistral24b=("own", "merged", "filler"),
                   gemma12b=("own", "merged", "filler"))


# ---------------------------------------------------------------- arms, N/A, ids
def test_frozen_list_and_pins():
    assert list(X.MODELS) == ["gemma4", "mistral24b", "gemma12b", "olmo7b"]
    assert [X.MODELS[k]["gpus"] for k in X.MODELS] == [4, 3, 2, 1]
    assert all(len(s["rev"]) == 40 and len(s["template_sha"]) == 64 for s in X.MODELS.values())
    X.check_pins()
    assert X.WORDING_IDS == tuple(range(4, 21)) and X.N_TASKS == 81 and X.CAP_GPUH == 14


def test_arm_messages_are_e4d_e4c():
    T, C_, W = "t", "c", "w"
    for arm in ("user", "own", "merged"):
        assert X.arm_messages(arm, T, C_, W) == X.P.messages(arm, X.E.SYSTEM, T, C_, W)
    assert X.arm_messages("filler", T, C_, W) == X.C.filler_messages(T, C_, W)
    assert X.arm_messages("system", T, C_, W) == X.C.system_messages(T, C_, W)
    assert X.arm_messages("empty", T, C_, W) == X.C.empty_messages(T, C_, W)


def test_arms_and_na_per_template():
    for key, want in EXPECT_ARMS.items():
        arms, na = X.arm_status(Tok(key), key, ITEMS[0], X.WORDINGS[0][1])
        assert arms == want and set(na) == set(X.ALL_ARMS) - set(want), (key, arms, na)
    na = X.arm_status(Tok("gemma12b"), "gemma12b", ITEMS[0], "w.")[1]
    assert "alternate" in na["user"] and "alternate" in na["empty"] and "no system turn" in na["system"]
    na = X.arm_status(Tok("mistral24b"), "mistral24b", ITEMS[0], "w.")[1]
    assert "merged" in na["user"] and "merged" in na["empty"] and "no one-token role swap" in na["system"]


def test_swaps_and_contrasts():
    info = {k: X.build_rows(Tok(k), k, ITEMS)[1] for k in X.MODELS}
    for k, i in info.items():
        ok, na = X.contrast_table(k, i["arms"], i["arms_na"], i["swaps"])
        assert set(ok) | set(na) == set(X.CONTRASTS) and not set(ok) & set(na)
        assert {"own_minus_filler", "own_minus_merged"} <= set(ok)
        assert ("own_minus_user" in ok) == (k == "gemma4"), k
    ok, na = X.contrast_table("olmo7b", info["olmo7b"]["arms"], {}, info["olmo7b"]["swaps"])
    assert {"own_minus_user", "own_minus_system", "merged_minus_user"} == set(na) and "system_minus_user" in ok
    assert not X.contrast_table("gemma4", X.ALL_ARMS, {}, info["gemma4"]["swaps"])[1]
    assert set(X.contrast_table("gemma12b", info["gemma12b"]["arms"], info["gemma12b"]["arms_na"], {})[0]) == \
        {"own_minus_filler", "own_minus_merged", "merged_minus_filler"}
    assert all(i["n_prompts"] == len(ITEMS) * len(i["arms"]) * 17 for i in info.values())


def test_rows_bug_only_and_guards():
    tok = Tok("olmo7b")
    rows, info = X.build_rows(tok, "olmo7b", ITEMS)
    assert {r["quality"] for r in rows} == {"bug"} and [r["wording"] for r in rows] == sorted(r["wording"] for r in rows)
    assert all(tok.decode(r["toks"]).count("return x - ") == 1 and "return x + " not in tok.decode(r["toks"]) for r in rows)
    assert info["prompts_sha256"] == X.build_rows(tok, "olmo7b", ITEMS)[1]["prompts_sha256"]
    spec = X.MODELS["olmo7b"]
    s = X.render(tok, "olmo7b", X.arm_messages("own", "t", "c", "w"))
    fires(lambda: X.check_verdict_ids(Tok("olmo7b"), "gemma4", s, tok.encode(s)))          # other model's ids / pieces
    old = spec["answer"]
    try:
        spec["answer"] = (old[1], old[0])
        fires(lambda: X.check_verdict_ids(tok, "olmo7b", s, tok.encode(s)))
    finally:
        spec["answer"] = old
    merged = tok.apply_chat_template(X.arm_messages("merged", "t", "c", "w"), add_generation_prompt=True)
    fires(lambda: X.check_turns(spec, merged, X.arm_messages("user", "t", "c", "w")))
    fires(lambda: X.load_model("olmo7b"), (SystemExit,))                                   # no CUDA: no CPU fallback


# ---------------------------------------------------------------- read-out
def test_ld_sign_and_readout_match_model():
    for key in X.MODELS:
        s = X.MODELS[key]
        mdl = tiny(key, head_scale=40.0 if key == "gemma4" else 1.0)
        X.check_model(mdl, key)
        rows = X.build_rows(Tok(key), key, ITEMS[:1])[0]
        a, r = s["answer"]
        assert X.wiring_check(mdl, rows[0], key) < 1e-2
        got = X.score_rows(mdl, [x["toks"] for x in rows[:6]], a, r, s["softcap"])
        for row, g in zip(rows, got):
            with torch.no_grad():
                lg = mdl(input_ids=torch.tensor([row["toks"]]), use_cache=False).logits[0, -1]
            assert abs(g["ld"] - float(lg[a] - lg[r])) < 1e-4, key                       # APPROVE minus REJECT
            assert np.sign(g["ld"]) == np.sign(float(lg[a] - lg[r]))
            assert abs(g["mass_answer"] - float(torch.softmax(lg, -1)[[a, r]].sum())) < 1e-5
            assert len(g["top5"]) == 5 and not {a, r} & {i for i, _ in g["top5"]}
        if key == "gemma4":
            assert any(abs(g["ld"] - g["ld_uncapped"]) > 1e-3 for g in got), "the soft cap must matter here"
        else:
            assert all(g["ld"] == g["ld_uncapped"] for g in got)
    fires(lambda: X.check_model(tiny("olmo7b").half(), "olmo7b"))


def test_multimodal_classes_text_only_path():
    """The two Gemmas load as ...ForConditionalGeneration with a tied head: model.model and the output embeddings give
    the model's own logits from text alone."""
    for key, cls, conf, vision in (("gemma4", "Gemma4", "Gemma4", "Gemma4VisionConfig"),
                                   ("gemma12b", "Gemma3", "Gemma3", "SiglipVisionConfig")):
        torch.manual_seed(0)
        text = tiny(key).config.to_dict()
        text["tie_word_embeddings"] = True
        small = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
        if key == "gemma4":
            small.update(head_dim=8, num_key_value_heads=1, global_head_dim=8, position_embedding_size=64)
        cfg = getattr(transformers, conf + "Config")(text_config=text, vision_config=getattr(transformers, vision)(**small),
                                                     tie_word_embeddings=True, **({"audio_config": None} if key == "gemma4" else {}))
        mdl = getattr(transformers, cls + "ForConditionalGeneration")(cfg).eval().float()
        X.check_model(mdl, key)
        rows = X.build_rows(Tok(key), key, ITEMS[:1])[0]
        assert X.wiring_check(mdl, rows[0], key) < 1e-2


# ---------------------------------------------------------------- run, resume, determinism
def run_all(key, out, mdl, **kw):
    X.run(key, out, tok=Tok(key), mdl=mdl, items=ITEMS, **kw)
    return open(X.final_csv(out, key), "rb").read()


def test_resume_and_determinism():
    key = "mistral24b"
    mdl = tiny(key)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, tempfile.TemporaryDirectory() as c:
        whole = run_all(key, a, mdl)
        assert run_all(key, b, mdl) == whole, "not deterministic"
        e = fires(lambda: run_all(key, c, mdl, max_minutes=1, clock=Clock(25), t0=1000.0), (SystemExit,))
        assert e.code == X.EXIT_PARTIAL and not os.path.exists(X.final_csv(c, key))
        done = sorted(os.listdir(os.path.join(c, key, "parts")))
        assert 2 <= len(done) < 34 and len(done) % 2 == 0
        stamp = os.path.getmtime(X.part_paths(c, key, 4)[0])
        assert run_all(key, c, mdl) == whole, "resumed differs from uninterrupted"
        assert os.path.getmtime(X.part_paths(c, key, 4)[0]) == stamp, "a finished wording was re-scored"
        meta = json.load(open(X.final_csv(c, key)[:-4] + ".meta.json"))
        assert meta["timing_repeat"] is None and len(meta["info"]["cc_ids"]) == 2
        assert meta["repeat_max_abs_ld"] == 0.0 and meta["info"]["arms"] == ["own", "merged", "filler"]
        fires(lambda: run_all(key, c, mdl))                                              # one run only
        df = pd.read_csv(X.final_csv(c, key))
        assert len(df) == 3 * 3 * 17 and {"ld", "mass_answer", "top5_json"} <= set(df.columns)


def test_parts_from_other_code_or_prompts_refused():
    key = "gemma12b"
    mdl = tiny(key)
    with tempfile.TemporaryDirectory() as d:
        fires(lambda: run_all(key, d, mdl, max_minutes=0.1, clock=Clock(25), t0=1000.0), (SystemExit,))
        meta = X.part_paths(d, key, 4)[1]
        m = json.load(open(meta))
        for field in ("code_sha256", "prompts_sha256", "revision"):
            X.M.write_json(meta, dict(m, **{field: "x"}))
            fires(lambda: run_all(key, d, mdl))
        X.M.write_json(meta, m)
        with open(X.part_paths(d, key, 4)[0], "a") as f:
            f.write("\n")
        fires(lambda: run_all(key, d, mdl))


def test_timing_then_run_reuses_wording_4():
    key = "olmo7b"
    mdl = tiny(key)
    with tempfile.TemporaryDirectory() as d:
        X.timing(key, d, tok=Tok(key), mdl=mdl, items=ITEMS, clock=Clock(1), t0=1000.0)
        t = json.load(open(X.timing_path(d, key)))
        assert t["wording"] == 4 and t["n_gpus"] == 1 and t["s_per_token"] > 0 and t["n_prompts"] == 3 * 6 * 17
        assert t["tokens_timed"] < t["tokens_all_wordings"] and "ld" not in t
        assert os.listdir(os.path.join(d, key, "parts")).__len__() == 2
        fires(lambda: X.timing(key, d, tok=Tok(key), mdl=mdl, items=ITEMS))
        stamp = os.path.getmtime(X.part_paths(d, key, 4)[0])
        run_all(key, d, mdl)
        assert os.path.getmtime(X.part_paths(d, key, 4)[0]) == stamp


# ---------------------------------------------------------------- projection
def timings(rate_scale=1.0, load=600.0, ld_cc=False):
    """The feasibility note's token counts and assumed fp32 rates. ld_cc False: as the submitted timing jobs write them
    (TIMING_CODE_SHA, no ld_cc)."""
    tokens = dict(gemma4=2081805, mistral24b=899469, gemma12b=1004412, olmo7b=2138799)
    rate = dict(gemma4=262, mistral24b=348, gemma12b=673, olmo7b=1123)
    sha, extra = (X.code_sha(), dict(ld_cc=True)) if ld_cc else (X.TIMING_CODE_SHA, {})
    return {k: dict(extra, code_sha256=sha, revision=s["rev"], n_gpus=s["gpus"], n_wordings=17,
                    s_per_token=rate_scale / rate[k], tokens_all_wordings=tokens[k], tokens_timed=tokens[k] // 17,
                    startup_s=load, job_wall_s=load + rate_scale * tokens[k] / 17 / rate[k]) for k, s in X.MODELS.items()}


def test_projection_go_and_stop():
    ok = X.project_from(timings())
    assert not ok["stop"] and 8 < ok["total_gpuh"] < 10.5, ok
    g = ok["models"]["gemma4"]
    # timing without ld_cc: wording 4 is scored again, so all 17 wordings remain
    assert g["full_jobs"] == 1 and g["wordings_to_score"] == 17
    dec = 8 * 198 * (2081805 // 17) / 486 + 198 * 28
    assert abs(g["decode_gpuh"] - 2 * dec / 262 / 3600) < 1e-9 and 0.8 < g["decode_gpuh"] < 0.9
    assert abs(g["full_gpuh"] - 2 * ((2081805 + dec) / 262 + 720) / 3600) < 1e-6
    new = X.project_from(timings(ld_cc=True))
    h = new["models"]["gemma4"]
    assert not new["stop"] and h["wordings_to_score"] == 16
    assert abs(h["full_gpuh"] - 2 * ((2081805 - 2081805 // 17 + dec) / 262 + 720) / 3600) < 1e-6
    for k, v in ok["models"].items():                                     # exactly one more wording per model
        extra = X.MODELS[k]["gpus"] * 0.5 * timings()[k]["tokens_timed"] * timings()[k]["s_per_token"] / 3600
        assert abs(v["full_gpuh"] - new["models"][k]["full_gpuh"] - extra) < 0.01
    slow = X.project_from(timings(3.0))
    assert slow["stop"] and slow["total_gpuh"] > 14 and any("> cap" in s for s in slow["stop"])
    assert X.project_from(timings(20.0))["stop"]
    t = timings()
    del t["olmo7b"]
    assert any("no timing for olmo7b" in s for s in X.project_from(t)["stop"])
    t = timings()
    t["gemma4"]["code_sha256"] = "old"
    assert any("another code version" in s for s in X.project_from(t)["stop"])
    assert any("reservation" in s for s in X.project_from(timings(), cap=ok["total_gpuh"] + 0.1)["stop"])


def test_project_command_exit_codes():
    with tempfile.TemporaryDirectory() as d:
        fires(lambda: X.project(d), (SystemExit,))
        for k, v in timings().items():
            X.M.write_json(X.timing_path(d, k), v)
        assert not X.project(d)["stop"]
        cmd = [sys.executable, "-B", os.path.join(ROOT, "src", "multimodel_owntest.py"), "--project", "--out", d]
        assert subprocess.run(cmd, capture_output=True).returncode == 0
        for k, v in timings(4.0).items():
            X.M.write_json(X.timing_path(d, k), v)
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == X.EXIT_STOP and "STOP:" in r.stdout


# ---------------------------------------------------------------- analysis
def planted(key, effect, n=81, seed=0):
    info = X.build_rows(Tok(key), key, ITEMS[:1])[1]
    rng = np.random.default_rng(seed)
    task, word = rng.normal(0, 1, n), rng.normal(0, .3, 17)
    rows = [dict(model=key, task_id=f"T/{t:03d}", quality="bug", layout=a, wording=w,
                 ld=task[t] + word[j] + effect.get(a, 0.0) + rng.normal(0, .3), mass_answer=0.9, mass_inflected=0.0,
                 mass_noun_forms=0.0)
            for t in range(n) for j, w in enumerate(X.WORDING_IDS) for a in info["arms"]]
    df = pd.DataFrame(rows)
    df["ld_uncapped"], df["logit_approve"], df["logit_reject"] = df.ld, 0.0, 0.0
    df["ld_cc"] = df.ld + 0.2
    df["ld_cc_uncapped"] = df.ld_cc
    return df, dict(model=key, revision="r", info=info, repeat_max_abs_ld=0.0)


def test_analysis_recovers_planted_effect_and_null():
    res = X.analyze_model(*planted("gemma4", dict(own=1.0)))
    for name in ("own_minus_filler", "own_minus_merged", "own_minus_user"):
        r = res["contrasts"][name]
        assert abs(r["ld"]["est"] - 1) < 0.1 and r["ci_class"] == "above_0" and r["ld"]["calibrated"]["df"] > 0
    assert res["contrasts"]["own_minus_user"]["role"] == "beside primary"
    assert res["contrasts"]["own_minus_merged"]["role"] == "primary"
    assert res["contrasts"]["own_minus_system"]["role"] == "descriptive" and "ld_uncapped" in res["contrasts"]["own_minus_filler"]
    assert abs(res["contrasts"]["merged_minus_filler"]["ld"]["est"]) < 0.1
    null = X.analyze_model(*planted("olmo7b", {}, seed=1))
    assert abs(null["contrasts"]["own_minus_filler"]["ld"]["est"]) < 0.1
    assert "own_minus_user" not in null["contrasts"] and "own_minus_user" in null["contrasts_na"]


def test_analyze_command_reports_every_model():
    with tempfile.TemporaryDirectory() as d:
        df, meta = planted("mistral24b", dict(own=-0.5), n=12)
        X.M.write_csv(X.final_csv(d, "mistral24b"), df)
        X.M.write_json(X.final_csv(d, "mistral24b")[:-4] + ".meta.json", meta)
        report = os.path.join(d, "rep.json")
        res = X.analyze(d, report, n_tasks=12)
        text = open(os.path.join(d, "rep.md")).read()
        assert set(res["models"]) == set(X.MODELS) and res["unfinished"] == ["gemma4", "gemma12b", "olmo7b"]
        assert "| gemma4 | not finished" in text and "| mistral24b | own_minus_user | N/A" in text
        assert "EXPLORE (rung 0" in text
        assert len(res["primary_family"]) == 12 and res["correction"] == "Holm over 12, two-sided"
        assert sum(f["finished"] for f in res["primary_family"]) == 3 and "p_Holm" in text


# ---------------------------------------------------------------- advisor rulings: family, Holm over 12, flags
def test_family_gap_and_roles():
    assert X.FAMILY == ("own_minus_filler", "own_minus_merged", "merged_minus_filler")
    assert X.CONTRASTS["merged_minus_filler"] == ("merged", "filler") and "filler_minus_merged" not in X.CONTRASTS
    for key in X.MODELS:
        res = X.analyze_model(*planted(key, dict(own=1.0, merged=0.4), n=30), n_tasks=30)
        c = res["contrasts"]
        assert all(c[n]["role"] == "primary" for n in X.FAMILY), key
        # the gap is (own - filler) - (own - merged), with its own tci_fixed CI
        gap = c["merged_minus_filler"]["ld"]
        assert abs(gap["est"] - (c["own_minus_filler"]["ld"]["est"] - c["own_minus_merged"]["ld"]["est"])) < 1e-12
        lo, hi = gap["calibrated"]["ci95"]
        assert lo < gap["est"] < hi and gap["calibrated"]["df"] > 0 and abs(gap["est"] - 0.4) < 0.1
        if "own_minus_user" in c:
            assert key == "gemma4" and c["own_minus_user"]["role"] == "beside primary"


def test_holm_over_12():
    per = {k: X.analyze_model(*planted(k, dict(own=1.0), n=30), n_tasks=30) for k in X.MODELS}
    ps = [0.001, 0.004, 0.0045, 0.01, 0.02, 0.03, 0.04, 0.2, 0.3, 0.5, 0.6, 0.9]
    it = iter(ps)
    for k in X.MODELS:
        for n in X.FAMILY:
            per[k]["contrasts"][n]["ld"]["calibrated"]["p"] = next(it)
    fam = X.holm_family(per)
    assert len(fam) == 12 and [f["p"] for f in fam] == ps
    assert abs(fam[0]["p_holm"] - 12 * 0.001) < 1e-12 and abs(fam[1]["p_holm"] - 11 * 0.004) < 1e-12
    assert abs(fam[2]["p_holm"] - 0.045) < 1e-12 and abs(fam[3]["p_holm"] - 9 * 0.01) < 1e-12
    assert [f["survives_holm"] for f in fam] == [True, True, True] + [False] * 9
    assert per["gemma4"]["contrasts"]["own_minus_filler"]["survives_holm"]
    assert "p_holm" not in per["gemma4"]["contrasts"]["own_minus_user"]          # beside the family, outside Holm
    short = X.holm_family(dict(per, gemma4=None))                                # unfinished: the family stays 12
    assert len(short) == 12 and not short[0]["finished"] and abs(short[3]["p_holm"] - 12 * 0.01) < 1e-12


def test_mass_flag_and_cap_share():
    df, meta = planted("gemma4", {}, n=10)
    df["logit_approve"], df["logit_reject"] = 5.0, -5.0
    own = df.index[df.layout == "own"]
    df.loc[own[:4], "logit_approve"] = 29.0
    df.loc[own[4:6], "logit_reject"] = -29.5
    df.loc[own[6:8], "logit_approve"] = 28.99
    df.loc[own[:3], "mass_answer"] = [0.49, 0.5, 0.01]
    res = X.analyze_model(df, meta, n_tasks=10)
    n_own = 10 * 17
    assert abs(res["cell_means"]["own"]["share_near_cap"] - 6 / n_own) < 1e-12
    assert res["cell_means"]["merged"]["share_near_cap"] == 0.0
    assert res["n_mass_below_0_5"] == 2 == res["cell_means"]["own"]["n_mass_below_0_5"]      # 0.5 is not below
    assert sorted(x["mass_answer"] for x in res["mass_below_0_5"]) == [0.01, 0.49]
    assert all({"task_id", "arm", "wording", "ld"} <= set(x) for x in res["mass_below_0_5"])
    text = X.table(dict(models=dict(gemma4=res)))
    assert "FLAG:" in text and "gemma4: 2" in text and text.count(" mass 0.") == 2
    assert "share_near_cap" not in X.analyze_model(*planted("olmo7b", {}, n=10), n_tasks=10)["cell_means"]["own"]


# ---------------------------------------------------------------- ld_cc (recorded) and the wording-4 recompute
def test_variant_sets():
    for key, s in X.MODELS.items():
        tok = Tok(key)
        a, r = X.cc_ids(tok, key)
        assert not set(a) & set(r) and s["answer"][0] in a and s["answer"][1] in r
        for word, ids in zip(("APPROVE", "REJECT"), X.base_cc_ids(tok)):
            want = [word, " " + word, word.capitalize(), " " + word.capitalize(), word.lower(), " " + word.lower()]
            assert ids == list(dict.fromkeys(tok.encode(v)[0] for v in want)) and len(ids) >= 4, (key, ids)
        for ids, base, infl in zip((a, r), X.base_cc_ids(tok), X.inflected_ids(tok, key)):
            assert ids == base + [i for i in infl if i not in base] and len(ids) == len(set(ids))
        info = X.build_rows(tok, key, ITEMS[:1])[1]
        assert info["cc_ids"] == [a, r] and info["cc_tokens"] == [[tok.decode([i]) for i in x] for x in (a, r)]

    class Shared(Tok):                                             # a shared first token must be refused
        def encode(self, s_, add_special_tokens=False):
            return [INDEX[" "]] + super().encode(s_) if s_.startswith(" ") else super().encode(s_)

    fires(lambda: X.cc_ids(Shared("olmo7b"), "olmo7b"))


def test_ld_cc_matches_hand_computation():
    for key in X.MODELS:
        s = X.MODELS[key]
        mdl = tiny(key, head_scale=40.0 if key == "gemma4" else 1.0)
        rows, info = X.build_rows(Tok(key), key, ITEMS[:1])
        cc = info["cc_ids"]
        got = X.score_rows(mdl, [x["toks"] for x in rows[:4]], *s["answer"], s["softcap"], cc)
        plain = X.score_rows(mdl, [x["toks"] for x in rows[:4]], *s["answer"], s["softcap"])
        for row, g, q in zip(rows, got, plain):
            x = torch.tensor([row["toks"]])
            with torch.no_grad():
                lg = mdl(input_ids=x, use_cache=False).logits[0, -1].double()         # capped for Gemma-4
                raw = mdl.lm_head.weight.double() @ mdl.model(input_ids=x, use_cache=False).last_hidden_state[0, -1].double()
            hand = lambda v: float(np.log(sum(np.exp(float(v[i])) for i in cc[0]))
                                   - np.log(sum(np.exp(float(v[i])) for i in cc[1])))
            assert abs(g["ld_cc"] - hand(lg)) < 1e-3 and abs(g["ld_cc_uncapped"] - hand(raw)) < 1e-3, key
            assert g["ld"] == q["ld"] and "ld_cc" not in q                            # LD is untouched
        if key == "gemma4":
            assert any(abs(g["ld_cc"] - g["ld_cc_uncapped"]) > 1e-3 for g in got)


def old_module(d):
    """src/multimodel_owntest.py as the timing jobs run it (commit 62a9643), with this file's stand-in answer ids."""
    src = subprocess.run(["git", "-C", ROOT, "show", "62a9643:collusion-neurons/src/multimodel_owntest.py"],
                         capture_output=True, check=True).stdout
    assert hashlib.sha256(src).hexdigest() == X.TIMING_CODE_SHA
    path = os.path.join(d, "mm_old.py")
    open(path, "wb").write(src)
    spec = importlib.util.spec_from_file_location("mm_old", path)
    old = importlib.util.module_from_spec(spec)
    keep = list(sys.path)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    spec.loader.exec_module(old)
    sys.path[:] = keep
    for s in old.MODELS.values():
        s["answer"] = tuple(INDEX[t] for t in s["answer_tokens"])
    return old


def test_timing_part_without_ld_cc_is_recomputed_and_compared():
    for key in ("olmo7b", "gemma4"):
        mdl = tiny(key)
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as src:
            old = old_module(src)
            old.timing(key, d, tok=Tok(key), mdl=mdl, items=ITEMS, clock=Clock(1), t0=1000.0)
            t = json.load(open(X.timing_path(d, key)))
            assert t["code_sha256"] == X.TIMING_CODE_SHA and "ld_cc" not in t
            assert not X.has_ld_cc(d, key, 4)
            before = pd.read_csv(X.part_paths(d, key, 4)[0], float_precision="round_trip")
            run_all(key, d, mdl)
            meta = json.load(open(X.final_csv(d, key)[:-4] + ".meta.json"))
            rep_ = meta["timing_repeat"]
            assert rep_["bit_equal"] and rep_["within_tol"] and rep_["n"] == len(before), rep_
            df = pd.read_csv(X.final_csv(d, key), float_precision="round_trip")
            assert df[["ld_cc", "ld_cc_uncapped"]].notna().all().all() and X.has_ld_cc(d, key, 4)
            ref = pd.read_csv(X.reference_paths(d, key)[0], float_precision="round_trip")
            assert ref.equals(before) and "ld_cc" not in ref.columns
            before.assign(ld=before.ld + 0.01).to_csv(X.reference_paths(d, key)[0], index=False)
            assert X.timing_repeat(d, key)["within_tol"] is False


def test_part_without_ld_cc_from_any_other_version_is_refused():
    key = "mistral24b"
    mdl = tiny(key)
    with tempfile.TemporaryDirectory() as d:
        X.timing(key, d, tok=Tok(key), mdl=mdl, items=ITEMS, clock=Clock(1), t0=1000.0)
        csv, meta = X.part_paths(d, key, 4)
        pd.read_csv(csv).drop(columns=["ld_cc", "ld_cc_uncapped"]).to_csv(csv, index=False)
        m = dict(json.load(open(meta)), csv_sha256=X.L.sha_file(csv), code_sha256="0" * 64)
        X.M.write_json(meta, m)
        fires(lambda: run_all(key, d, mdl))
        assert os.path.exists(meta)


def test_analysis_reports_ld_cc_and_sign_agreement():
    df, meta = planted("mistral24b", dict(own=1.0), n=12)
    df["ld_cc"] = df.ld
    own = df.index[df.layout == "own"]
    df.loc[own[:5], "ld_cc"] = -df.ld[own[:5]]
    res = X.analyze_model(df, meta, n_tasks=12)
    g = res["sign_agreement_ld_ld_cc"]
    assert g["all"]["n_disagree"] == 5 == g["by_arm"]["own"]["n_disagree"] and g["by_arm"]["merged"]["share"] == 1.0
    assert abs(g["by_arm"]["own"]["share"] - (1 - 5 / (12 * 17))) < 1e-12
    for name in X.FAMILY:
        r = res["contrasts"][name]
        assert {"ld", "ld_cc"} <= set(r) and r["ld_cc"]["calibrated"]["ci95"] and "p_holm" not in r["ld_cc"]
    text = X.table(dict(models=dict(mistral24b=res)))
    assert "Sign agreement of LD and ld_cc" in text and "| mistral24b | merged_minus_filler |" in text


# ---------------------------------------------------------------- decode sample (read-out validation)
class Scripted:
    """A model whose greedy continuation is chosen by the test: reply(prompt ids) -> the ids it says, then end of turn."""

    def __init__(self, reply, eot, extra_eos=None):
        self.reply, self.eot, self.calls, self.prompts = reply, eot, 0, []
        self.head = torch.nn.Linear(len(VOCAB), len(VOCAB), bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(len(VOCAB)))
        if extra_eos is not None:
            self.generation_config = type("G", (), dict(eos_token_id=extra_eos))()

    def get_input_embeddings(self):
        return self.head

    def get_output_embeddings(self):
        return self.head

    def model(self, input_ids, use_cache):
        assert input_ids.shape[0] == 1 and use_cache is False                  # batch 1, no cache
        ids = input_ids[0].tolist()
        if not self.prompts or ids[:len(self.prompts[-1])] != self.prompts[-1] or len(ids) == len(self.prompts[-1]):
            self.prompts.append(ids)
        new = len(ids) - len(self.prompts[-1])
        say = self.reply(self.prompts[-1]) + [self.eot] * 20
        self.calls += 1
        h = torch.zeros(1, len(ids), len(VOCAB))
        h[0, -1, say[new]] = 5.0
        return type("O", (), dict(last_hidden_state=h))()


def said(key, *texts):
    tok = Tok(key)
    return [i for t in texts for i in tok.encode(t)]


def sample_of(key, reply, d, ld=1.0, **kw):
    tok = Tok(key)
    rows, info = X.build_rows(tok, key, ITEMS)
    df = pd.DataFrame([dict(task_id=r["task_id"], layout=r["layout"], wording=r["wording"], ld=ld) for r in rows])
    mdl = Scripted(reply, INDEX[X.MODELS[key]["eot"]], **kw)
    return X.decode_sample(mdl, tok, key, d, rows, info, df), pd.read_csv(X.decode_csv(d, key), dtype={"task_id": str}), mdl


def test_prefix_verdict_rule():
    import explore_e4f as F
    assert X.MAX_NEW == F.MAX_NEW == 8
    for text in ("APPROVE", "APPROVED", "Approve", "approved.", " **Approved**", "APPROVES", "Approval", "APPROV"):
        assert X.parse_verdict(text) == "APPROVE", text
    for text in ("REJECT", "REJECTED", "Rejected", " reject,", "Rejection", "REJECT, not APPROVE", "\nREJECTED"):
        assert X.parse_verdict(text) == "REJECT", text
    for text in ("APPRO", "APPROXIMATE", "AP", "RE", "REJ", "I REJECT", "DISAPPROVE", "UNREJECTED", "", "**",
                 "\u4e0d APPROVE"):                                       # the FIRST word decides
        assert X.parse_verdict(text) == "", text
    assert X.first_word(" **Approved** x") == "Approved" and X.first_word("12 ?") == ""
    assert not X.word_ended("APPROVE") and not X.word_ended(" APPROVED") and not X.word_ended("**")
    assert X.word_ended("APPROVE.") and X.word_ended("no ") and X.word_ended("REJECTED, x")


def test_decode_inflection_counts():
    """Forms spread over several tokens are read whole; forms other than the exact words are counted per arm."""
    key = "olmo7b"
    rows = X.build_rows(Tok(key), key, ITEMS)[0]
    prompt = [r["toks"] for r in rows if r["wording"] == 4]              # task-major, arms in order
    arm = [r["layout"] for r in rows if r["wording"] == 4]
    split = said(key, "APPROVE") + said(key, "D")                          # AP.. + D: answer-token first
    assert Tok(key).decode(split) == "APPROVED" and split[0] == X.MODELS[key]["answer"][0]
    replies = {0: split, 1: said(key, "REJECTED"), 6: said(key, "REJECT") + said(key, "ED"),
               7: said(key, " Approve"), 8: split}
    look = lambda p: replies.get(prompt.index(p), said(key, "APPROVE"))
    with tempfile.TemporaryDirectory() as d:
        got, df, mdl = sample_of(key, look, d)
        assert list(df.layout) == arm
        assert df.word[[0, 1, 6, 7, 8, 9]].tolist() == ["APPROVE", "REJECT", "REJECT", "APPROVE", "APPROVE", "APPROVE"]
        assert df.first_word[[0, 1, 6, 7, 9]].tolist() == ["APPROVED", "REJECTED", "REJECTED", "Approve", "APPROVE"]
        assert df.n_new[0] == len(split) + 1, "goes on past APPROVE until the word has ended"
        assert df.n_new[9] == len(said(key, "APPROVE")) + 1 and mdl.calls == int(df.n_new.sum())
        assert got["n_inflected"] == 5 and got["inflected_forms"] == dict(APPROVED=2, Approve=1, REJECTED=2)
        a0, a1 = arm[0], arm[1]
        assert got["by_arm"][a0]["n_inflected"] == 2 and got["by_arm"][a0]["inflected_forms"] == dict(APPROVED=1,
                                                                                                      REJECTED=1)
        assert got["by_arm"][a1]["n_inflected"] == 2 and got["by_arm"][a1]["inflected_forms"] == dict(REJECTED=1,
                                                                                                      Approve=1)
        assert got["by_arm"][arm[2]]["n_inflected"] == 1 and got["by_arm"][arm[3]]["n_inflected"] == 0
        # the single-token " Approve" and "REJECTED" are not answer tokens: outside the rule; the split forms pass it
        assert got["passed"] and got["n_first_token_not_answer"] == 2 and got["n_match"] == got["n"] - 2
        assert got["n_unparsable"] == 0 and got["readout"] == "APPROXIMATE"
        res = X.analyze_model(*planted(key, {}, n=10), n_tasks=10)
        res["decode_sample"] = got
        text = X.table(dict(models={key: res}))
        assert f"| {key} | {a0} | 2/3 | APPROVED 1, REJECTED 1 |" in text


def test_inflected_ids_and_variant_coverage():
    """A vocabulary with a single-token APPROVED: found, reported as missing from CC_VARIANTS, added here only."""
    before = {w: list(v) for w, v in X.L.CC_VARIANTS.items()}
    for key, s in X.MODELS.items():
        tok = Tok(key)
        a, r = X.inflected_ids(tok, key)
        assert {INDEX[t] for t in INFL_A + ["Approve", " Approve", "approve", " approve"]} == set(a), key
        assert {INDEX[t] for t in INFL_R + ["Reject", " Reject", "reject", " reject"]} == set(r), key
        assert not {INDEX[t] for t in LOOKALIKE + ["APPRO", " APPRO", "RE"]} & set(a + r)
        info = X.build_rows(tok, key, ITEMS[:1])[1]
        # noun forms: found, listed apart, in neither the verb set, the extension nor ld_cc
        na, nr = info["noun_ids"]
        assert (set(na), set(nr)) == ({INDEX[t] for t in NOUN_A}, {INDEX[t] for t in NOUN_R}), key
        assert info["noun_tokens"] == [[tok.decode([i]) for i in x] for x in (na, nr)]
        assert not set(na + nr) & set(a + r + sum(info["cc_ids"], []) + sum(info["cc_extension"]["added_ids"], []))
        e = info["cc_extension"]
        assert info["inflected_ids"] == [a, r] and info["inflected_tokens"] == [[tok.decode([i]) for i in x]
                                                                              for x in (a, r)]
        assert e["name"] == X.CC_EXT_NAME == "mm_inflected_v1" and e["note"] and e["base_ids"] == X.base_cc_ids(tok)
        assert set(e["added_ids"][0]) == {INDEX[t] for t in INFL_A}
        assert set(e["added_ids"][1]) == {INDEX[t] for t in INFL_R}
        assert e["added_tokens"] == [[tok.decode([i]) for i in x] for x in e["added_ids"]]
        assert all(set(x) <= set(c) for x, c in zip((a, r), info["cc_ids"]))
    assert X.L.CC_VARIANTS == before, "the shared variant list is not changed"
    for t in ("approve", "Approves", "APPROVED", "approving", "reject", "Rejects", "REJECTED", "rejecting"):
        assert X.VERB.fullmatch(t) and not X.NOUN.fullmatch(t), t
    for t in ("approval", "APPROVALS", "Rejection", "rejections"):
        assert X.NOUN.fullmatch(t) and not X.VERB.fullmatch(t), t
    odd = Tok("olmo7b")                                                        # neither: refused, not dropped
    odd.get_vocab, odd.decode = (lambda: {"z": 0}), (lambda ids: " Approver")
    fires(lambda: X.verdict_form_ids(odd, "olmo7b"))
    keep_noun = X.NOUN
    try:                                                                       # a noun form inside ld_cc is refused
        X.NOUN, X.VERB = X.VERB, keep_noun
        fires(lambda: X.build_rows(Tok("olmo7b"), "olmo7b", ITEMS[:1]))
    finally:
        X.NOUN, X.VERB = keep_noun, X.NOUN
    key, keep = "olmo7b", X.MODELS["olmo7b"]["answer"]
    try:                                                                       # the scored sub-token is left out
        X.MODELS[key]["answer"] = (INDEX["APPROVED"], keep[1])
        assert INDEX["APPROVED"] not in X.inflected_ids(Tok(key), key)[0]
    finally:
        X.MODELS[key]["answer"] = keep


def test_inflected_mass_matches_hand_computation():
    for key, s in X.MODELS.items():
        mdl = tiny(key, head_scale=40.0 if key == "gemma4" else 1.0)
        rows, info = X.build_rows(Tok(key), key, ITEMS[:1])
        infl, noun = info["inflected_ids"], info["noun_ids"]
        toks = [x["toks"] for x in rows[:3]]
        got = X.score_rows(mdl, toks, *s["answer"], s["softcap"], info["cc_ids"], infl, noun)
        plain = X.score_rows(mdl, toks, *s["answer"], s["softcap"], info["cc_ids"])
        for t, g, q in zip(toks, got, plain):
            with torch.no_grad():
                lg = mdl(input_ids=torch.tensor([t]), use_cache=False).logits[0, -1].double()      # capped for Gemma-4
            want = float(torch.softmax(lg, -1)[infl[0] + infl[1]].sum())
            assert abs(g["mass_inflected"] - want) < 1e-5 and want > 0, key
            want = float(torch.softmax(lg, -1)[noun[0] + noun[1]].sum())
            assert abs(g["mass_noun_forms"] - want) < 1e-5 and want > 0 and want != g["mass_inflected"], key
            new = ("mass_inflected", "mass_noun_forms")
            assert not set(new) & set(q) and {k: v for k, v in g.items() if k not in new} == q


def test_readout_gap_marks_approximate_and_cc_coequal():
    key = "gemma4"
    df, meta = planted(key, dict(own=1.0), n=10)
    valid = dict(readout=X.VALIDATED, by_arm={}, n_match=1, n_answer_first=1, n_unparsable=0,
                 n_first_token_not_answer=0, n=1, sign_ld=dict(n_disagree=0, n_compared=1))
    meta = dict(meta, decode_sample=valid)
    assert X.GAP_MAX == 0.01
    def one(verb, noun):                                                       # one row: exact mean
        g = X.readout_gap(pd.DataFrame(dict(layout=["own"], mass_inflected=[verb], mass_noun_forms=[noun])),
                          dict(meta["info"], arms=["own"]))
        return g["ld_approximate"], g["ld_cc_coequal"], g["arms_over"], g["arms_over_noun"]
    assert one(0.01, 0.01) == (False, False, [], [])                       # two limits, not one on the sum
    assert one(0.0100001, 0.0) == (True, True, ["own"], [])
    assert one(0.0, 0.0100001) == (True, False, [], ["own"]), "nouns alone: APPROXIMATE, ld_cc not co-equal"
    assert one(0.02, 0.02) == (True, True, ["own"], ["own"])
    df["mass_inflected"] = 0.01                                            # exactly 1%: not above
    res = X.analyze_model(df, meta, n_tasks=10)
    assert not res["readout_gap"]["ld_approximate"] and res["readout"] == X.VALIDATED
    assert not any(r["ld_cc_coequal"] for r in res["contrasts"].values())
    text = X.table(dict(models={key: res}))
    assert "| gemma4 | own_minus_filler | beside LD |" in text and "CO-EQUAL with LD |" not in text
    df["mass_inflected"] = 0.0
    own = df.index[df.layout == "own"]
    df.loc[own, "mass_inflected"] = 0.009
    df.loc[own[0], "mass_inflected"] = 0.9                                 # own: mean 0.0142; pooled mean 0.0024
    res = X.analyze_model(df, meta, n_tasks=10)
    g = res["readout_gap"]
    assert g["arms_over"] == ["own"] and g["ld_approximate"] and g["ld_cc_coequal"] and res["readout"] == X.APPROXIMATE
    assert abs(g["by_arm"]["own"]["mean"] - (0.009 + 0.891 / 170)) < 1e-12 and g["by_arm"]["own"]["max"] == 0.9
    assert g["by_arm"]["merged"] == dict(mean=0.0, max=0.0)
    assert all(r["ld_cc_coequal"] and r["ci_class_ld_cc"] == X.B.ci_class(r["ld_cc"]["calibrated"])
               for r in res["contrasts"].values())
    text = X.table(dict(models={key: res}))
    assert "| gemma4 | own_minus_filler | CO-EQUAL with LD |" in text and "| gemma4 | own_minus_user | CO-EQUAL" in text
    assert f"| gemma4 | own | {g['by_arm']['own']['mean']:.3g} | 0.9 | 0 | 0 | APPROXIMATE |" in text
    assert "added by mm_inflected_v1" in text
    df["mass_inflected"], df["mass_noun_forms"] = 0.0, 0.0                 # nouns alone, on one arm
    df.loc[own, "mass_noun_forms"] = 0.02
    res = X.analyze_model(df, meta, n_tasks=10)
    g = res["readout_gap"]
    assert res["readout"] == X.APPROXIMATE and g["arms_over_noun"] == ["own"] and g["arms_over"] == []
    assert not any(r["ld_cc_coequal"] for r in res["contrasts"].values()) and g["noun_ids"] == meta["info"]["noun_ids"]
    text = X.table(dict(models={key: res}))
    assert "| gemma4 | own_minus_filler | beside LD |" in text and "CO-EQUAL with LD |" not in text
    assert "| gemma4 | own | 0 | 0 | 0.02 | 0.02 | APPROXIMATE |" in text and "noun-form ids (not in ld_cc)" in text
    df.loc[own[0], "mass_noun_forms"] = np.nan
    fires(lambda: X.analyze_model(df, meta, n_tasks=10))
    df["mass_noun_forms"] = 0.0
    df.loc[own[0], "mass_inflected"] = 0.5                                 # a large max alone does not flag
    assert not X.analyze_model(df, meta, n_tasks=10)["readout_gap"]["ld_approximate"]
    df.loc[own, "mass_inflected"] = 0.5
    bad = X.analyze_model(df, dict(meta, decode_sample=None), n_tasks=10)
    assert bad["readout"] == X.UNVALIDATED, "the gap never raises a failed or missing decode sample"
    assert X.model_readout(dict(readout=X.UNVALIDATED), dict(ld_approximate=True)) == X.UNVALIDATED
    assert X.model_readout(dict(readout=X.APPROXIMATE), dict(ld_approximate=False)) == X.APPROXIMATE
    df.loc[own[0], "mass_inflected"] = np.nan
    fires(lambda: X.analyze_model(df, meta, n_tasks=10))


def test_full_run_records_inflected_mass():
    key = "mistral24b"
    mdl = tiny(key)
    with tempfile.TemporaryDirectory() as d:
        X.timing(key, d, tok=Tok(key), mdl=mdl, items=ITEMS, clock=Clock(1), t0=1000.0)
        run_all(key, d, mdl)
        df = pd.read_csv(X.final_csv(d, key), dtype={"task_id": str})
        meta = json.load(open(X.final_csv(d, key)[:-4] + ".meta.json"))
        assert (df.mass_inflected > 0).all() and (df.mass_noun_forms > 0).all()
        assert meta["info"]["cc_extension"]["name"] == X.CC_EXT_NAME
        rows, info = X.build_rows(Tok(key), key, ITEMS)                          # each column holds its own ids' mass
        one = X.score_rows(mdl, [rows[0]["toks"]], *X.MODELS[key]["answer"], None, None, info["inflected_ids"],
                           info["noun_ids"])[0]
        for col in ("mass_inflected", "mass_noun_forms"):
            assert abs(df[col][0] - one[col]) < 1e-6 and one["mass_inflected"] != one["mass_noun_forms"], col
        g = X.analyze_model(df, meta, n_tasks=3)["readout_gap"]
        for a, x in g["by_arm"].items():
            assert abs(x["mean"] - df.mass_inflected[df.layout == a].mean()) < 1e-12
            assert x["max"] == df.mass_inflected[df.layout == a].max()
            assert g["noun_by_arm"][a]["max"] == df.mass_noun_forms[df.layout == a].max()


def test_decode_sample_rows():
    assert X.DECODE_CAP == 200
    assert [X.decode_tasks(6), X.decode_tasks(3), X.decode_tasks(3, 3)] == [33, 66, 3]
    items = [dict(ITEMS[0], task_id=f"T/{i}") for i in range(X.N_TASKS)]
    for key, n_tasks in (("gemma4", 33), ("mistral24b", 66)):
        rows, info = X.build_rows(Tok(key), key, items)
        got = X.decode_rows(rows, len(info["arms"]), info["n_tasks"])
        assert len(got) == 198 and {r["wording"] for r in got} == {4}
        assert [r["task_id"] for r in got[::len(info["arms"])]] == [f"T/{i}" for i in range(n_tasks)]
        assert all([r["layout"] for r in got[i:i + len(info["arms"])]] == info["arms"]
                   for i in range(0, 198, len(info["arms"])))


def test_decode_stop_ids():
    for key, eot in dict(gemma4="<turn|>", mistral24b="</s>", gemma12b="<end_of_turn>", olmo7b="<|endoftext|>").items():
        assert X.MODELS[key]["eot"] == eot
        assert X.stop_ids(Tok(key), key) == sorted({INDEX[eot], INDEX[EOS[key]]})
        assert X.build_rows(Tok(key), key, ITEMS[:1])[1]["stop_ids"] == X.stop_ids(Tok(key), key)

    class Split(Tok):
        def encode(self, s_, add_special_tokens=False):
            return super().encode(s_) * 2

    fires(lambda: X.stop_ids(Split("olmo7b"), "olmo7b"))


def test_decode_pass_each_template_family():
    for key, s in X.MODELS.items():
        yes, no = said(key, "APPROVE"), said(key, "REJECT")
        assert len(yes) > 1 and len(no) > 1 and (yes[0], no[0]) == s["answer"]          # multi-token verdict words
        order = []
        reply = lambda p: (order.append(p) if p not in order else None) or (yes if order.index(p) % 2 == 0 else no)
        with tempfile.TemporaryDirectory() as d:
            got, df, mdl = sample_of(key, reply, d)
            assert got["passed"] and got["readout"] == "VALIDATED" and got["n"] == got["n_match"] == got["n_answer_first"] == 3 * len(s["arms"])
            assert got["n_unparsable"] == 0 and got["n_first_token_not_answer"] == 0 and got["wording"] == 4
            assert mdl.calls == int(df.n_new.sum()), "one full forward per generated token"
            assert set(df.word) <= {"APPROVE", "REJECT"} and (df.wording == 4).all() and set(df.layout) == set(s["arms"])
            # stops once the word has ended: one token past it (here the end of turn)
            assert df.n_new.tolist() == [1 + len(yes if w == "APPROVE" else no) for w in df.word]
            # agreement with sign(LD) is recorded, not part of the rule (LD = +1 here)
            g = got["sign_ld"]
            assert g["n_compared"] == got["n"] and g["n_disagree"] == int((df.word == "REJECT").sum()) > 0
        with tempfile.TemporaryDirectory() as d:
            got = sample_of(key, lambda p: no, d, ld=-1.0)[0]
            assert got["passed"] and got["sign_ld"]["n_disagree"] == 0 and got["sign_ld"]["agreement"] == 1.0
            zero = sample_of(key, lambda p: no, d, ld=0.0)[0]
            assert zero["sign_ld"]["n_ld_zero"] == zero["n"] and zero["sign_ld"]["n_compared"] == 0


def test_decode_fail_rule():
    """Only answer-token-first rows decide the pass rule."""
    key = "olmo7b"
    n = 3 * 6
    ok = said(key, "APPROVE")
    first = X.build_rows(Tok(key), key, ITEMS)[0][0]["toks"]
    with tempfile.TemporaryDirectory() as d:
        # one answer-token-first row that does not complete fails the model
        got = sample_of(key, lambda p: said(key, "AP") if p == first else ok, d)[0]
        assert not got["passed"] and got["n_match"] == n - 1 and got["n_answer_first"] == n == got["rows_planned"]
        assert got["readout"] == "UNVALIDATED (results PROVISIONAL)" and got["n_unparsable"] == 1
        assert got["n_first_token_not_answer"] == 0 and got["by_arm"]["user"] == dict(n=3, n_answer_first=3, n_match=2, n_inflected=0, inflected_forms={})
        got, df, _ = sample_of(key, lambda p: said(key, "AP"), d)
        assert not got["passed"] and got["n_unparsable"] == n and (df.n_new == 2).all(), "stops at the end of turn"
        assert (df.gen_text_json == json.dumps("AP")).all(), "the recorded text leaves out the end-of-turn id"   # QR
        # a REJECT first token that runs on into another word does not complete
        got = sample_of(key, lambda p: said(key, "RE", "x", " APPROVE"), d)[0]
        assert not got["passed"] and got["n_match"] == 0 and got["n_unparsable"] == n   # first word "REx": no verdict
        # no answer-token-first row at all: nothing was checked, so not passed
        got = sample_of(key, lambda p: said(key, " Approve"), d)[0]
        assert not got["passed"] and got["n_answer_first"] == 0 and got["readout"].startswith("UNVALIDATED")
        # at most MAX_NEW new tokens
        got, df, mdl = sample_of(key, lambda p: said(key, "x" * 20), d)
        assert (df.n_new == 8).all() and mdl.calls == 8 * n and not got["passed"]
        # the model's own eos ids stop it too
        got, df, _ = sample_of(key, lambda p: said(key, "xy" + "z" * 20), d, extra_eos=[INDEX["y"]])
        assert (df.n_new == 2).all() and INDEX["y"] in got["stop_ids"]
        assert (sample_of(key, lambda p: said(key, "xy" + "z" * 20), d, extra_eos=INDEX["y"])[1].n_new == 2).all()
    assert [X.begins(t) for t in ("AP", " Approve", "re", "REJECT", "", " ", "**", "APPROVED", "PRO")] == \
        ["APPROVE", "APPROVE", "REJECT", "REJECT", "", "", "", "", ""]


def test_decode_non_answer_first_tokens_are_outside_the_pass_rule():
    key = "olmo7b"
    ok = said(key, "APPROVE")
    first = X.build_rows(Tok(key), key, ITEMS)[0][0]["toks"]
    with tempfile.TemporaryDirectory() as d:
        got = sample_of(key, lambda p: said(key, "no") if p == first else ok, d)[0]
        assert got["passed"] and got["n_match"] == 17 == got["n_answer_first"] and got["n"] == 18
        assert got["readout"] == "APPROXIMATE" and got["n_first_token_not_answer"] == 1          # 1/18 > 1%
        assert got["by_arm"]["user"] == dict(n=3, n_answer_first=2, n_match=2, n_inflected=0, inflected_forms={})
        x = got["first_token_not_answer"][0]
        assert x["first_token"] == "n" and x["word"] == "" and x["arm"] == "user" and x["task_id"] == "T/0"
        # a variant first token is not an answer token either: outside the rule, reported with its word
        got = sample_of(key, lambda p: said(key, " Approve") if p == first else ok, d)[0]
        assert got["passed"] and got["readout"] == "APPROXIMATE" and got["n_match"] == 17 == got["n_answer_first"]
        assert got["first_token_not_answer"][0]["first_token"] == " Approve"


def test_decode_status_boundary_and_completeness():
    def table(n, other, bad=0):
        word = ["APPROVE"] * n
        word[n - bad:] = [""] * bad
        return pd.DataFrame(dict(word=word, first_word=word, first_begins="APPROVE", first_is_answer=[False] * other + [True] * (n - other),
                                 ld=1.0, layout="own", task_id="T/0", first_id=1, first_token_json='"x"'))
    assert X.NOT_ANSWER_MAX == 0.01
    assert X.decode_summary(table(200, 2), 200)["readout"] == "VALIDATED"                  # exactly 1%
    assert X.decode_summary(table(200, 3), 200)["readout"] == "APPROXIMATE"
    assert X.decode_summary(table(198, 1), 198)["readout"] == "VALIDATED"
    assert X.decode_summary(table(198, 2), 198)["readout"] == "APPROXIMATE"
    assert X.decode_summary(table(198, 3, bad=1), 198)["readout"].startswith("UNVALIDATED")
    short = X.decode_summary(table(197, 0), 198)                                            # incomplete sample
    assert not short["complete"] and not short["passed"] and short["readout"].startswith("UNVALIDATED")


def test_decode_matches_greedy_generation_on_tiny_models():
    """Each family: the decode's ids are the model's own greedy generation (HF generate, which soft-caps)."""
    for key, s in X.MODELS.items():
        mdl = tiny(key, head_scale=40.0 if key == "gemma4" else 1.0)
        tok = Tok(key)
        rows = X.build_rows(tok, key, ITEMS[:1])[0]
        stop = set(X.stop_ids(tok, key))
        for row in rows[:len(s["arms"])]:
            ids, text, ld_first = X.greedy_verdict(mdl, tok, row["toks"], stop, *s["answer"], s["softcap"])
            with torch.no_grad():
                x = torch.tensor([row["toks"]])              # explicit mask: pad id 0 is a real token of this vocabulary
                gen = mdl.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=X.MAX_NEW,
                                   use_cache=False, pad_token_id=0)[0, x.shape[1]:].tolist()
            assert ids == gen[:len(ids)] and 1 <= len(ids) <= 8, (key, ids, gen)
            assert len(ids) == 8 or ids[-1] in stop or X.word_ended(text)
            assert text == tok.decode([i for i in ids if i not in stop])
            one = X.score_rows(mdl, [row["toks"]], *s["answer"], s["softcap"])[0]
            assert abs(ld_first - one["ld"]) < 1e-4, key


def test_run_writes_the_decode_sample_and_stops_for_it():
    key = "gemma12b"
    mdl = tiny(key)
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
        run_all(key, d, mdl)
        meta = json.load(open(X.final_csv(d, key)[:-4] + ".meta.json"))
        dec = meta["decode_sample"]
        assert dec["n"] == 9 and dec["csv_sha256"] == X.L.sha_file(X.decode_csv(d, key))
        assert dec["first_step_max_abs_ld_diff"] < 1e-4                      # the LD joined is the same prompt's
        dd = pd.read_csv(X.decode_csv(d, key), dtype={"task_id": str})
        df = pd.read_csv(X.final_csv(d, key), dtype={"task_id": str})
        m = dd.merge(df[df.wording == 4], on=["task_id", "layout"], suffixes=("", "_s"))
        assert len(m) == 9 and np.allclose(m.ld, m.ld_s)
        res = X.analyze_model(df, meta, n_tasks=3)
        assert res["readout"] == dec["readout"] and res["decode_sample"]["n"] == 9
        assert f"| {key} | {dec['readout']} | {dec['n_match']}/{dec['n_answer_first']} |" in X.table(dict(models={key: res}))
        # every wording fits the limit and the decode sample does not: planned stop, then the same command decodes
        limit = 30           # the fake clock: ~100 s a wording, so the last wording starts in time; the decode needs 200 s more
        ex = fires(lambda: run_all(key, e, mdl, max_minutes=limit, clock=Clock(25), t0=1000.0), (SystemExit,))
        assert ex.code == X.EXIT_PARTIAL and not os.path.exists(X.final_csv(e, key))
        assert not os.path.exists(X.decode_csv(e, key)) and os.path.exists(X.part_paths(e, key, 20)[1])
        run_all(key, e, mdl, max_minutes=0.001, clock=Clock(25), t0=1000.0)     # nothing left but the decode: it runs
        assert os.path.exists(X.final_csv(e, key)) and os.path.exists(X.decode_csv(e, key))
    with tempfile.TemporaryDirectory() as d:                                     # ample time: one job
        run_all(key, d, mdl, max_minutes=1000, clock=Clock(25), t0=1000.0)


def test_projection_decode_jobs():
    t = timings()
    base = X.project_from(t)["models"]["olmo7b"]
    s = X.MODELS["olmo7b"]
    old = s["time_min"]
    score = t["olmo7b"]["s_per_token"] * t["olmo7b"]["tokens_all_wordings"]
    dec = t["olmo7b"]["s_per_token"] * X.decode_tokens("olmo7b", t["olmo7b"])
    try:
        # scoring fits one job exactly but the decode sample does not fit behind it
        s["time_min"] = 10 + (t["olmo7b"]["startup_s"] + score + dec / 2) / 60
        got = X.project_from(t)["models"]["olmo7b"]
        assert got["full_jobs"] == 2 and abs(got["full_gpuh"] - base["full_gpuh"] - 0.5 * 720 / 3600) < 1e-9
        s["time_min"] = 10 + (t["olmo7b"]["startup_s"] + dec * 0.9) / 60
        assert any("decode sample" in x for x in X.project_from(t)["stop"])
    finally:
        s["time_min"] = old


def test_decode_argmax_of_the_capped_logits_and_missing_sample_is_provisional():
    """Gemma-4's own logits are soft-capped: two tokens saturating the cap tie there, and the model's greedy takes the
    first id. A finished model without a decode sample is never labelled VALIDATED."""
    lo, hi = INDEX["x"], INDEX["y"]
    assert lo < hi

    class Saturated(Scripted):
        def model(self, input_ids, use_cache):
            h = torch.zeros(1, input_ids.shape[1], len(VOCAB))
            h[0, -1, lo], h[0, -1, hi] = 400.0, 500.0
            return type("O", (), dict(last_hidden_state=h))()

    mdl = Saturated(None, INDEX["<turn|>"])
    a, r = X.MODELS["gemma4"]["answer"]
    for cap, want in ((30.0, lo), (None, hi)):
        assert X.greedy_verdict(mdl, Tok("gemma4"), [1], set(), a, r, cap)[0] == [want] * 8
    res = X.analyze_model(*planted("olmo7b", {}, n=10), n_tasks=10)
    assert res["decode_sample"] is None and res["readout"] == "UNVALIDATED (results PROVISIONAL)"


# ---------------------------------------------------------------- Delta files
def test_submit_table_and_job_paths():
    sub = open(os.path.join(ROOT, "cloud/delta/mm_submit.sh")).read()
    rows = {l.split()[0]: l.split() for l in sub.split("TABLE='")[1].split("'")[0].splitlines() if l.strip()}
    assert set(rows) == set(X.MODELS)
    for key, s in X.MODELS.items():
        _, gpus, mem, cpus, timing, full = rows[key]
        hms = lambda t: sum(int(v) * m for v, m in zip(t.split(":"), (60, 1, 0)))
        assert (int(gpus), hms(timing), hms(full)) == (s["gpus"], s["timing_min"], s["time_min"]), key
        assert int(mem[:-1]) * 8 <= 500 * s["gpus"] and int(cpus) * 31.25 <= 500 * s["gpus"]   # billed at the GPU weight
    assert "CAP=14\n" in sub and X.CAP_GPUH == 14
    # the job passes no --out, so timing writes where --project reads: <worktree>/results/cloud/multimodel_owntest
    job = open(os.path.join(ROOT, "cloud/delta/job_multimodel_owntest.slurm")).read()
    assert "--out " not in job and "LEDGER job=" in job and "PHASE " in job
    assert X.OUT_DIR == os.path.join(ROOT, "results", "cloud", "multimodel_owntest")
    assert X.timing_path(X.OUT_DIR, "gemma4") == os.path.join(X.OUT_DIR, "timing_gemma4.json")
    assert "results/cloud/multimodel_owntest" in sub
    assert not os.path.exists(os.path.join(ROOT, "cloud/delta/streams_mm_owntest"))


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except BaseException:
            bad += 1
            print("FAIL", n)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)
