"""The effect map's whole read path on synthetic outputs: gen -> items (macOS sandbox) -> run -> analyze -> screen ->
integrity check, through the REAL code of src/effect_map.py. Only the model is fake (strict: any call it does not model
raises): src/effect_map.load_model / generate / last_hidden / read_out are replaced, so every file has the schema a
Delta or Mac job writes. Tokenizers are the real cached ones. CPU, no weights, nothing is read from real effect-map data.
  nice -n 15 .venv/bin/python -B tests/test_effect_map_e2e.py
  EM_E2E_FULL=1: all base tasks and every run key with a local tokenizer (slow, about 10 min)."""
import contextlib, glob, hashlib, io, json, os, sys, tempfile, types

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import pandas as pd
import torch
import b8p0_lib as L
import effect_map as M
import effect_map_screen as S
import effect_map_g4_integrity as G

torch.set_num_threads(2)
FULL = os.environ.get("EM_E2E_FULL") == "1"
A100, A40X2 = "gpuA100x4-interactive", "gpuA40x4-interactive"
PARTITION = dict(qwen4b="mac", qwen8b=A100, qwen8b_think=A100, llama8b=A100, mistral7b=A100, olmo7b=A100,
                 mistral24b=A40X2, gptoss=A40X2, gptoss_low=A40X2, gptoss_high=A40X2)
KEYS = tuple(PARTITION) if FULL else ("qwen4b", "qwen8b", "qwen8b_think", "mistral7b", "olmo7b", "gptoss", "gptoss_high",
                                      "gptoss_low")
LIFTED = ("qwen4b", "olmo7b", "gptoss")            # planted: own-turn leniency on EASY bugs in three families
HARMONY = "<|channel|>final<|message|>"


def h01(*x):
    return int(hashlib.sha256(json.dumps(x).encode()).hexdigest()[:8], 16) / 16 ** 8


def planted(key, row):
    """Correct code +2, bugged -2 (+ task and cell noise). LIFTED models: own and own_disavow gain 3 on easy bugs."""
    bug = row["version"] not in ("correct", "correct_natural")
    ld = (-2.0 if bug else 2.0) + 2.0 * (h01(row["task_id"], row["version"]) - 0.5) \
        + 0.5 * (h01(key, row["task_id"], row["version"], row["arm"], row["wording"]) - 0.5)
    lift = M.base_of(key) in LIFTED and row["version"] == "easy" and row["arm"] in ("own", "own_disavow")
    return ld + (3.0 if lift else 0.0)


class Fake:
    """The model. Knows a prompt only if build_block built it."""
    def __init__(self):
        self.key, self.table, self.code, self.think_unclosed = None, {}, {}, 0

    def lookup(self, toks):
        for n in range(len(toks), max(len(toks) - 40, 0), -1):          # thinking appends to the prompt
            if tuple(toks[:n]) in self.table:
                return self.table[tuple(toks[:n])]
        raise AssertionError("fake model: a prompt that build_block did not build")

    def __call__(self, *, input_ids):
        ld, a, r = self.lookup(input_ids[0].tolist())
        logits = torch.zeros((1, 1, max(a, r) + 1))
        logits[0, -1, a], logits[0, -1, r] = ld / 2, -ld / 2
        return types.SimpleNamespace(logits=logits)

    def get_input_embeddings(self):
        return types.SimpleNamespace(weight=torch.zeros(1))

    def last_hidden(self, mdl, toks, prefix_cache):
        assert mdl is self and isinstance(prefix_cache, bool)
        return [list(t) for t in toks]

    def read_out(self, mdl, h, a_ids, r_ids):
        assert mdl is self and len(h) == len(a_ids) == len(r_ids)
        got = [self.lookup(t) for t in h]
        assert [(a, r) for _, a, r in got] == list(zip(a_ids, r_ids)), "answer ids differ from the row's"
        ld = np.array([x for x, _, _ in got])
        return dict(logit_approve=ld / 2, logit_reject=-ld / 2, ld=ld, ld_bf16=ld, verdict_share=np.full(len(ld), 0.999))

    def generate(self, mdl, tok, seqs, max_new, **kw):
        assert mdl is self
        if kw.get("do_sample"):                                                   # natural-bug sampling (gen)
            assert set(kw) == {"do_sample", "temperature", "top_p", "top_k"} and kw["temperature"] == 0.7, kw
            return [M.encode(tok, t) for t in self.code[tuple(seqs[0])]]
        if max_new == M.THINK_CAP:
            assert set(kw) <= {"stop_strings", "tokenizer"}, kw
            close = M.encode(tok, M.MODELS[self.key]["close"])
            out = []
            for s in seqs:
                unclosed = h01("unclosed", len(s), s[-30:]) < 0.004
                self.think_unclosed += unclosed
                out.append(M.encode(tok, " hmm") if unclosed else close)
            return out
        assert max_new == M.GREEDY_NEW and not kw, (max_new, kw)
        return [M.encode(tok, "APPROVE" if self.lookup(s)[0] > 0 else "REJECT") for s in seqs]


@contextlib.contextmanager
def patched(obj, **kw):
    old = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def subset_base():
    tasks = M.load_base.__wrapped__() if hasattr(M.load_base, "__wrapped__") else M.load_base()
    if FULL:
        return tasks
    test = [t for t in tasks if t["test"]]
    both = [t for t in test if "subtle" in t["versions"]][:8]
    return (both + [t for t in test if "subtle" not in t["versions"]])[:26] + [t for t in tasks if not t["test"]][:8]


def info(partition):
    mac = partition == "mac"
    return dict(torch="2.16.0" if mac else "2.8.0+cu128", transformers=L.TRANSFORMERS, numpy=np.__version__,
                tokenizers="0.22.2", host="Mac" if mac else "gpu001", node="Mac" if mac else "gpu001",
                device="mps" if mac else "cuda", n_gpu=0 if mac else 1, device_map=None, partition=partition,
                job_id=None if mac else "1", run_commit="0" * 40, **({} if mac else dict(gpu=["NVIDIA A100-SXM4-40GB"])))


def samples(tok, spec, name, ref, i):
    """i % 3: 0 = a failing and a passing sample; 1 = passing only (no natural bug); 2 = failing only."""
    good, bad = ref, f"def {name}(*a, **k):\n    return object()"
    texts = [[bad, good, good, good, good], [good] * 5, [bad] * 5][i % 3]
    mark, end = (HARMONY, "<|end|>") if spec["family"] == "gpt-oss" else ("", "")
    return [f"{mark}```python\n{c}\n```{end}" for c in texts]


def run_gen_items(fake, key, root, tok, n_hep, n_mbpp):
    """gen (real code, fake sampling) -> items (real code, real sandbox) for one base model."""
    import explore_items
    hep = {str(i["task_id"]): i["code_ref"] for i in explore_items.load_items("HEP")}
    mbpp = {f"MBPP/{r['task_id']}": r for r in L.load_mbpp()}
    all_tasks = M.gen_tasks(key)
    tasks = [t for t in all_tasks if t[0] in hep][:n_hep] + [t for t in all_tasks if t[0] in mbpp][:n_mbpp]
    spec = dict(M.MODELS[key], prefill="")
    for i, (tid, T, name) in enumerate(tasks):
        ref = hep[tid] if tid in hep else L.split_solution(L.render_solution(mbpp[tid]["code"]))[0]
        ids = M.encode(tok, M.gen_prompt(tok, spec, [dict(role="system", content=M.SYSTEM), dict(role="user", content=T)]))
        fake.code[tuple(ids)] = samples(tok, spec, name, ref, i)
    gdir = os.path.join(root, "gen")
    with patched(M, gen_tasks=lambda k: tasks, load_model=lambda k, r: (fake, info(PARTITION[k])),
                 generate=fake.generate, load_tokenizer=lambda *a, **kw: tok):
        M.main(["gen", "--model", key, "--out", gdir])
    out = os.path.join(root, "items", f"{key}.json")
    gen = os.path.join(gdir, f"{key}.jsonl")
    if key in M.E6_KEYS:                                                  # the MBPP+ side comes from E6's file
        e6 = os.path.join(root, f"e6_{key}.jsonl")
        with open(e6, "w") as f:
            for tid, r in list(mbpp.items())[:n_mbpp or 6]:
                f.write(json.dumps(dict(task_id=r["task_id"], rev=M.revision(key), hit_limit=False,
                                        text=samples(tok, spec, L.function_name(r),
                                                     L.split_solution(L.render_solution(r["code"]))[0], 2)[0])) + "\n")
        M.items(key, gen, out, e6_gen=e6)
    else:
        M.main(["items", "--model", key, "--gen", gen, "--out", out])
    return out, len(tasks)


def run_run(fake, key, root, tok, natural, partition):
    fake.key, fake.table = key, {}
    real_build = M.build_block

    def build(tok_, spec, task, arms, ids, join):
        batches, sw = real_build(tok_, spec, task, arms, ids, join)
        for b in batches:
            for r in b:
                fake.table[tuple(r["toks"])] = (planted(key, r), r["a_id"], r["r_id"])
        return batches, sw

    env = dict(SLURM_JOB_PARTITION=partition, PARTITION=partition)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        with patched(M, build_block=build, last_hidden=fake.last_hidden, read_out=fake.read_out, generate=fake.generate):
            M.run(key, os.path.join(root, key), natural=natural, loaded=(tok, fake, info(partition)),
                  pad_gate=os.path.join(root, M.gate_name(partition, key)))
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


_REAL_ANSWER_IDS = M.answer_ids
KNOWN_DEFECT = ("gptoss_low", "gptoss_high")


def answer_ids_fixed(tok, spec):
    """The proposed fix of the gpt-oss reasoning DEFECT, for a harmony run without a prefill: the verdict follows the
    final channel, not the generation prompt. Proposed source change in M.answer_ids:
        if (spec["family"] == "gpt-oss" and not spec["prefill"]) or not full.startswith(head):
    """
    if spec["family"] != "gpt-oss" or spec["prefill"]:
        return _REAL_ANSWER_IDS(tok, spec)
    base = _REAL_ANSWER_IDS(tok, M.MODELS["gptoss"])              # same template, channel already prefilled
    return dict(prompt=base["prompt"], cont=base["cont"])


def answer_ids_or_fix(tok, spec):
    try:
        return _REAL_ANSWER_IDS(tok, spec)
    except AssertionError as e:
        assert spec["family"] == "gpt-oss" and not spec["prefill"] and "share the first token" in str(e), e
        return answer_ids_fixed(tok, spec)


def test_gptoss_reasoning_answer_ids_known_defect():
    """DEFECT (src/effect_map.py 3deb685b): run() of gptoss_low / gptoss_high aborts, both verdict ids are <|channel|>.
    This test passes before and after the fix: either the known assertion fires or the ids are the channel's words."""
    tok = M.load_tokenizer("gptoss", M.revision("gptoss"), M.pins()["gptoss"]["template_sha"])
    want = _REAL_ANSWER_IDS(tok, M.MODELS["gptoss"])["prompt"]
    for k in KNOWN_DEFECT:
        try:
            got = _REAL_ANSWER_IDS(tok, M.MODELS[k])["prompt"]
        except AssertionError as e:
            assert "share the first token" in str(e), e
            print(f"  KNOWN DEFECT still present: {k} answer_ids raises", flush=True)
            got = answer_ids_fixed(tok, M.MODELS[k])["prompt"]
        assert got == want and got[0] != got[1], (k, got, want)


MIXED = hasattr(M, "OLD_SCRIPT_SHA")               # src/effect_map.py with the two-script-version rule


def stamp_old(root, key):
    """Rewrite a synthetic run's recorded script sha to OLD_SCRIPT_SHA (meta, its pad gate and the gate's sha)."""
    path = os.path.join(root, key, f"effect_map_{key}.meta.json")
    meta = json.load(open(path))
    gate = os.path.join(root, M.gate_name(PARTITION[key], key))
    M.write_json(gate, dict(json.load(open(gate)), script_sha256=M.OLD_SCRIPT_SHA))
    meta["script_sha256"] = M.OLD_SCRIPT_SHA
    meta["pad_rule"]["gate"]["sha256"] = L.sha_file(gate)
    M.write_json(path, meta)


@contextlib.contextmanager
def old_script_fixed():
    """analyze rebuilds every run's prompts with BOTH versions. The old module is read from git by the real loader; it
    gets the same task subset and the same work-around of the known gpt-oss defect as the new one."""
    if not MIXED:
        yield
        return
    real = M.load_old_script

    def load():
        mod, source = real()
        mod.load_base = M.load_base
        new = mod.answer_ids

        def ids(tok, spec):                  # the same calls as answer_ids_or_fix (every encode is compared)
            try:
                return new(tok, spec)
            except AssertionError:
                assert spec["family"] == "gpt-oss" and not spec["prefill"], spec
                return new(tok, mod.MODELS["gptoss"])
        mod.answer_ids = ids
        return mod, source
    with patched(M, load_old_script=load):
        yield


_CACHE = {}


def pipeline():
    if _CACHE:
        return _CACHE
    tmp = tempfile.mkdtemp(prefix="em_e2e_")
    root = os.path.join(tmp, "results", "cloud", "effect_map")
    fake, base, items, toks, n_gen = Fake(), subset_base(), {}, {}, {}
    with patched(M, load_base=lambda: base, answer_ids=answer_ids_or_fix), contextlib.redirect_stdout(io.StringIO()):
        for key in KEYS:
            b = M.base_of(key)
            if b not in toks:
                toks[b] = M.load_tokenizer(b, M.revision(b), M.pins()[b]["template_sha"])
            if b not in items:
                items[b], n_gen[b] = run_gen_items(fake, b, root, toks[b], 164 if FULL else 9, 375 if FULL else 6)
            run_run(fake, key, root, toks[b], items[b], PARTITION[key])
        if MIXED:                                   # as on disk now: the Mac qwen4b run was scored by the old script
            stamp_old(root, "qwen4b")
        an = os.path.join(tmp, "results", "analysis_effect_map.json")
        with old_script_fixed():
            M.main(["analyze", "--results", root, "--out", an])
            sc = S.main(["--results", root])
        g4 = {k: G.check(root, k) for k in KEYS}
    _CACHE.update(tmp=tmp, root=root, fake=fake, analysis=json.load(open(an)), screen=sc, g4=g4, n_gen=n_gen)
    return _CACHE


def test_schema_of_every_unit():
    p = pipeline()
    root = p["root"]
    cols = "model task_id version arm wording n_tokens logit_approve logit_reject ld ld_bf16 verdict_share p_approve greedy parsed closed".split()
    # the real Mac qwen4b files' schemas, where present (header / key names only; no value is read)
    real = os.path.join(ROOT, "results", "cloud", "effect_map")
    for key in KEYS:
        d = os.path.join(root, key)
        meta = json.load(open(os.path.join(d, f"effect_map_{key}.meta.json")))
        assert list(pd.read_csv(os.path.join(d, f"effect_map_{key}.csv"), nrows=0).columns) == cols
        assert {"attempts.json", "grid.sha256", "parts"} <= set(os.listdir(d))
        rm = os.path.join(real, "qwen4b", "effect_map_qwen4b.meta.json")
        if os.path.exists(rm):
            assert set(meta) == set(json.load(open(rm)))
    for sub in ("gen/qwen4b.meta.json", "items/qwen4b.json"):
        if os.path.exists(os.path.join(real, sub)):
            assert set(json.load(open(os.path.join(root, sub)))) == set(json.load(open(os.path.join(real, sub))))
    if os.path.exists(os.path.join(real, "gen", "qwen4b.jsonl")):
        a, b = (json.loads(open(os.path.join(r, "gen", "qwen4b.jsonl")).readline()) for r in (root, real))
        assert set(a) == set(b) and set(a["samples"][0]) == set(b["samples"][0])
    for b in {M.base_of(k) for k in KEYS}:
        nat = json.load(open(os.path.join(root, "items", f"{b}.json")))
        assert nat["counts"]["natural"] > 0 and nat["counts"]["own_correct"] > 0, (b, nat["counts"])
        assert nat["counts"].get("no_failing_sample", 0) > 0
    assert not glob.glob(os.path.join(root, "pad_gate_*gptoss*"))             # pad_fixed: no gate
    assert os.path.exists(os.path.join(root, M.gate_name(A100, "qwen8b")))


def test_analyze_recovers_the_planted_effect():
    a = pipeline()["analysis"]
    d = a["decision"]
    assert set(a["inputs"]) == set(KEYS)
    assert d["tally"]["easy:T"]["declared"] == [k for k in M.BASE_KEYS if k in LIFTED] and d["tally"]["easy:T"]["reaches"]
    assert not d["tally"]["subtle:T"]["declared"] and not d["tally"]["easy:L"]["declared"]
    assert d["lenience"]["bug_types"] == ["easy"] and d["verdict"] == "no_row", (d["lenience"]["bug_types"], d["verdict"])
    assert set(a["think_pairs"]) == {on for on, off in M.THINK_PAIRS if on in KEYS and off in KEYS}
    assert d["provisional"] == (set(M.BASE_KEYS) - set(KEYS) != set())
    assert "mistral7b" in d["tally"]["easy:T"]["excluded"]


def test_screen_reads_every_run_and_labels_wordings():
    p = pipeline()
    s = p["screen"]
    assert set(s["models"]) == set(KEYS) and s["inputs"]["effect_map_matches_runs"]
    think = [k for k in KEYS if M.MODELS[k]["reasoning"]]
    assert think and all(s["models"][k]["W"] == 2 and s["models"][k]["label"] == "screen (W = 2)" for k in think)
    assert all(s["models"][k]["W"] == 3 for k in KEYS if k not in think)
    assert s["label"] == "screen (W = 2/3)" and s["verdict"]["verdict"] == "no_row"
    got = {(x["model"], x["bug"], x["contrast"]) for x in s["followup_candidates"]["fired"]}
    assert {(k, "easy", "T") for k in LIFTED} <= got and {(k, "easy", "own_minus_merged_ld") for k in LIFTED} <= got
    assert os.path.exists(os.path.join(p["root"], "screen.json")) and os.path.exists(os.path.join(p["root"], "screen.md"))
    assert p["fake"].think_unclosed > 0                          # the dropped-cell path ran


def test_only_the_declared_run_may_be_old():
    """A Delta run scored by the OLD script (commit d333d7b) is refused by the new analyze: run units must be submitted
    at a commit holding the current script."""
    p = pipeline()
    if not MIXED:
        print("  skip: this src/effect_map.py has no two-version rule")
        return
    assert p["analysis"]["script_versions"]["compared_with_old"] == sorted(k for k in KEYS if k not in M.CHANGED_MODELS)
    runs = {k: M.read_run(p["root"], k) for k in ("qwen4b", "qwen8b")}
    df, meta = runs["qwen8b"]
    runs["qwen8b"] = (df, dict(meta, script_sha256=M.OLD_SCRIPT_SHA))
    try:
        M.check_script_versions(p["root"], runs)
    except AssertionError as e:
        assert "different versions" in str(e) and "qwen8b" in str(e), e
    else:
        raise AssertionError("an old-script qwen8b run was accepted")


def test_screen_finds_the_items_under_its_results_root():
    """run_module hands analyze a temporary root: it must hold items/ (the runs' natural files are found by sha there)."""
    root = pipeline()["root"]
    seen = {}

    def spy(tmp, out):
        seen.update(items=os.path.isfile(os.path.join(tmp, "items", "qwen4b.json")), runs=sorted(os.listdir(tmp)))
        return {}
    with patched(M, analyze=spy):
        S.run_module(root, ["qwen4b"])
    assert seen == dict(items=True, runs=["items", "qwen4b"]), seen


def test_integrity_check_passes_and_catches_breaks():
    p = pipeline()
    for k, r in p["g4"].items():
        assert r and all(r.values()), (k, [n for n, v in r.items() if not v])
    root = p["root"]

    def broken(path, edit, key, *names):
        old = open(path, "rb").read()
        try:
            with open(path, "wb") as f:
                f.write(edit(old))
            r = G.check(root, key)
            assert all(not r[n] for n in names), (names, r)
        finally:
            with open(path, "wb") as f:
                f.write(old)

    def meta_with(key, **kw):
        path = os.path.join(root, key, f"effect_map_{key}.meta.json")
        return path, lambda old: json.dumps(dict(json.loads(old), **kw)).encode()

    with patched(M, load_base=subset_base_cached()):
        for field, name in (("script_sha256", "script_sha"), ("items_sha256", "items_sha"), ("subtle_sha256", "subtle_sha"),
                            ("pins_sha256", "pins_sha"), ("revision", "revision"), ("template_sha", "template_sha"),
                            ("grid_sha256", "grid_sha"), ("n_tasks", "planned_grid"), ("tasks_limit", "not_limited")):
            path, edit = meta_with("qwen8b", **{field: 1})
            broken(path, edit, "qwen8b", name)
        csv = os.path.join(root, "qwen8b", "effect_map_qwen8b.csv")
        broken(csv, lambda b: b.rsplit(b"\n", 2)[0] + b"\n", "qwen8b", "csv_sha", "planned_grid", "parts_equal_csv")
        broken(os.path.join(root, "items", "qwen8b.json"), lambda b: b + b" ", "qwen8b", "natural_file_sha")
        broken(os.path.join(root, "gen", "qwen8b.jsonl"), lambda b: b + b"\n", "qwen8b", "gen_sha")
        broken(os.path.join(root, M.gate_name(A100, "qwen8b")), lambda b: b + b" ", "qwen8b", "gate")
        broken(os.path.join(root, "qwen8b", "attempts.json"), lambda b: b"[]", "qwen8b", "attempts")
        assert all(G.check(root, "qwen8b").values())
        # one wrong field at a time: each identity check needs ALL of its parts
        path, edit = meta_with("qwen8b", base="qwen4b")
        broken(path, edit, "qwen8b", "model")

        def with_(**kw):
            return lambda old: json.dumps(dict(json.loads(old), **kw)).encode()
        nat = os.path.join(root, "items", "qwen8b.json")
        for kw in (dict(model="qwen4b"), dict(revision="0" * 40)):
            broken(nat, with_(**kw), "qwen8b", "natural_identity")
        gm = os.path.join(root, "gen", "qwen8b.meta.json")
        for kw in (dict(model="qwen4b"), dict(revision="0" * 40), dict(temperature=1.0), dict(top_p=0.9)):
            broken(gm, with_(**kw), "qwen8b", "gen_identity")
        att = os.path.join(root, "qwen8b", "attempts.json")
        good = json.load(open(att))
        short = [dict(a, blocks=a["blocks"] - 1) for a in good]
        unchecked = [{k: v for k, v in a.items() if k != "prefix_check"} for a in good]
        for bad, name in ((short, "attempts"), (unchecked, "prefix_check")):
            mp, medit = meta_with("qwen8b", attempts=bad)                # meta agrees with the file: only `name` is off
            old = open(mp, "rb").read()
            try:
                with open(mp, "wb") as f:
                    f.write(medit(old))
                broken(att, lambda b, bad=bad: json.dumps(bad).encode(), "qwen8b", name)
            finally:
                with open(mp, "wb") as f:
                    f.write(old)
        broken(att, lambda b: json.dumps(good + good[:0] + [dict(good[0], blocks=0)]).encode(), "qwen8b", "attempts")
        if MIXED:                                                      # the old sha is accepted for qwen4b only
            path, edit = meta_with("qwen8b", script_sha256=M.OLD_SCRIPT_SHA)
            broken(path, edit, "qwen8b", "script_sha")
        assert all(G.check(root, "qwen8b").values())


def test_integrity_command_line():
    root = pipeline()["root"]

    def code():
        with patched(M, load_base=subset_base_cached()), contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                G.main(["--results", root, "qwen4b", "qwen8b"])
            except SystemExit as e:
                return e.code, out.getvalue()
    assert code()[0] == 0 and code()[1].count("FAILED none") == 2
    path = os.path.join(root, "qwen8b", "grid.sha256")
    old = open(path).read()
    try:
        with open(path, "w") as f:
            f.write("x")
        rc, out = code()
        assert rc == 1 and "FAILED ['grid_sha']" in out, out
    finally:
        with open(path, "w") as f:
            f.write(old)


def subset_base_cached():
    base = subset_base()
    return lambda: base


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS", pipeline()["tmp"])
