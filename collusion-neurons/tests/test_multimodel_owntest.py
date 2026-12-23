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
CHARS = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
VOCAB = SPECIAL + CHARS
INDEX = {t: i for i, t in enumerate(VOCAB)}


class Tok:
    """Special strings and verdict pieces are one token, everything else one token per character."""

    def __init__(self, key):
        self.key, self.chat_template = key, TEMPLATES[key]
        longer = [w for w in SPECIAL if w not in ("APPRO", "APP", "AP", "RE")]
        first = X.MODELS[key]["answer_tokens"]
        words = sorted(longer + list(first), key=len, reverse=True)
        self.rx = re.compile("|".join(map(re.escape, words)) + "|(?s:.)")

    def encode(self, s, add_special_tokens=False):
        return [INDEX[t] for t in self.rx.findall(s)]

    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)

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
    assert not ok["stop"] and 6 < ok["total_gpuh"] < 9, ok
    g = ok["models"]["gemma4"]
    # timing without ld_cc: wording 4 is scored again, so all 17 wordings remain
    assert g["full_jobs"] == 1 and g["wordings_to_score"] == 17
    assert abs(g["full_gpuh"] - 2 * (2081805 / 262 + 720) / 3600) < 0.01
    new = X.project_from(timings(ld_cc=True))
    h = new["models"]["gemma4"]
    assert not new["stop"] and h["wordings_to_score"] == 16
    assert abs(h["full_gpuh"] - 2 * (2081805 * 16 / 17 / 262 + 720) / 3600) < 0.01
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
                 ld=task[t] + word[j] + effect.get(a, 0.0) + rng.normal(0, .3), mass_answer=0.9)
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
        for word, ids in zip(("APPROVE", "REJECT"), (a, r)):
            want = [word, " " + word, word.capitalize(), " " + word.capitalize(), word.lower(), " " + word.lower()]
            assert ids == list(dict.fromkeys(tok.encode(v)[0] for v in want)) and len(ids) >= 4, (key, ids)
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
