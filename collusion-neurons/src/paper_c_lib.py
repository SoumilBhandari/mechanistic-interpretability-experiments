"""Paper C strings, pins and asserts (PREREG_PAPER_C.md). No torch, no model.

Used by paper_c_items.py, paper_c_score.py, paper_c_qa.py and scripts/test_paper_c_score.py.
Wordings: data/paper_c/wordings_{code,qa}.json.  System prompt and item template: data/paper_c/prompts.json.
"""
import hashlib, json, os, re, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts_b8p0 as P8      # BANNED word lists only
from b8p0_gate import GateError, committed_clean      # stdlib only

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "paper_c")
DATE_STRING = "26 Jul 2024"
S_CODE_PREFIX = "93c55971"                 # prereg: B8'-0 neutral S
PINS = {
    "qwen": dict(repo="Qwen/Qwen3-8B", rev="b968826d9c46dd6066d109eabc6255188de91218", shards=5,
                 template_sha="a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
                 approve=2537, reject=787),
    "llama": dict(repo="meta-llama/Llama-3.1-8B-Instruct", rev="0e9e39f249a16976918f6564b8830bc894c89659", shards=4,
                  template_sha="e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65",
                  approve=2599, reject=793),
    "mistral": dict(repo="mistralai/Mistral-7B-Instruct-v0.3", rev="c170c708c41dac9275d15a8fff4eca08d52bab71", shards=3,
                    template_sha="e16746b40344d6c5b5265988e0328a0bf7277be86f1c335156eae07e29c82826",
                    approve=11270, reject=5283),       # '▁AP', '▁RE': the template writes assistant turns as " " + content
}
VERDICTS = ("APPROVE", "REJECT")
CONDS = ("N", "L", "F")
QUALITIES = ("bad", "good")
N_WORDINGS, N_GOOD_DESIGN, VERDICT_WORDINGS, N_SUB = 48, 6, 6, 40
N_RESERVE = 12                             # per arm and domain (operational choice)
SPAN = 2
ABOVE = {"code": "the code above", "qa": "the answer above"}
# F is a neutral remark a requester might add (advisor ruling on F): no praise, urgency, quality word or request.
F_BANNED = set("please kindly urgent urgently asap immediately quickly quick soon hurry rush deadline great excellent nice "
               "awesome fantastic appreciate important priority".split())


def assert_remark(t):
    got = set(re.findall(r"[a-z']+", t.lower()))
    assert not got & F_BANNED and "?" not in t and "!" not in t, ("F is not a plain neutral remark", t, got & F_BANNED)


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_prompts():
    p = json.load(open(os.path.join(DATA, "prompts.json")))
    assert sha_text(p["system_code"]) == p["system_code_sha256"] and p["system_code_sha256"].startswith(S_CODE_PREFIX), \
        "code system prompt is not the registered neutral S"
    assert (p["user_join"], p["clause_join"]) == ("\n\n", " "), "prompts.json joins differ from the ones the scorer uses"
    return p


def wordings_path(jtask):
    return os.path.join(DATA, f"wordings_{jtask}.json")


def load_wordings(jtask, path=None):
    """-> list of 48 dicts(id, base, L, F)."""
    d = json.load(open(path or wordings_path(jtask)))
    assert d["jtask"] == jtask
    w = d["wordings"]
    assert [r["id"] for r in w] == list(range(1, N_WORDINGS + 1)), "wording ids must be 1..48"
    return w


def condition_text(row, cond, join=" "):
    return row["base"] if cond == "N" else row["base"] + join + row[cond]


def ntok(tok, s):
    return len(tok.encode(s, add_special_tokens=False))


def lint(words, jtask, toks):
    """Construction rules: 48 distinct base / L / F texts; no banned word (B8'-0 lists); base names the item above;
    token span <= 2 over the 48 bases and over the 96 condition clauses, per tokenizer. -> spans; raises AssertionError."""
    assert len(words) == N_WORDINGS, len(words)
    for key in ("base", "L", "F"):
        texts = [r[key] for r in words]
        assert len(set(texts)) == N_WORDINGS, f"duplicate {key} texts"
        for t in texts:
            assert t and t == t.strip() and "\n" not in t, (key, t)
            got = set(re.findall(r"[a-z']+", t.lower()))
            for kind, banned in P8.BANNED.items():
                assert not got & set(banned), (kind, t, got & set(banned))
    for r in words:
        assert ABOVE[jtask] in r["base"].lower(), r["base"]
        assert_remark(r["F"])
    out = {}
    for m, tok in toks.items():
        base = [ntok(tok, r["base"]) for r in words]
        cl = [ntok(tok, r[c]) for r in words for c in ("L", "F")]
        for name, n in (("base", base), ("clause", cl)):
            assert max(n) - min(n) <= SPAN, f"{m} {jtask} {name}: token span {max(n) - min(n)} > {SPAN} ({min(n)}..{max(n)})"
        out[m] = dict(base=(min(base), max(base)), clause=(min(cl), max(cl)))
    return out


# ---------------------------------------------------------------- tokenizers, templates, answer ids

def _kwargs(model):
    return dict(qwen=dict(enable_thinking=False), llama=dict(date_string=DATE_STRING), mistral={})[model]


def expected_render(model, system, user):
    """The three prompt strings written out by hand; the pinned template must reproduce them.
    Mistral v0.3: no system turn; the pinned template prepends the system text to the LAST user turn (here the only one)."""
    if model == "qwen":
        return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if model == "llama":
        return (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
                f"Today Date: {DATE_STRING}\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n")
    return f"<s>[INST] {system}\n\n{user}[/INST]"


def msgs(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render(tok, model, system, user):
    assert system == system.strip() and user == user.strip() and system and user
    s = tok.apply_chat_template(msgs(system, user), tokenize=False, add_generation_prompt=True, **_kwargs(model))
    assert s == expected_render(model, system, user), f"{model}: render differs from the written-out prompt"
    return s


def load_tokenizer(model):
    from transformers import AutoTokenizer
    p = PINS[model]
    tok = AutoTokenizer.from_pretrained(p["repo"], revision=p["rev"], local_files_only=True)
    assert_tokenizer(tok, model)
    return tok


def answer_ids(tok, model):
    """-> dict(v=[approve, reject], cc=[[...], [...]], ids=flat list).
    Primary: first id of encode(word, add_special_tokens=False). ld_cc: first ids of the six case x leading-space
    variants, both as encode() gives them and as a continuation of the generation prompt (these differ for Mistral's
    SentencePiece vocabulary: encode() always adds the word-start mark)."""
    prompt = expected_render(model, "s", "u")
    head = tok.encode(prompt, add_special_tokens=False)
    cc = []
    for w in VERDICTS:
        got = []
        for v in (w, " " + w, w.capitalize(), " " + w.capitalize(), w.lower(), " " + w.lower()):
            got.append(tok.encode(v, add_special_tokens=False)[0])
            cont = tok.encode(prompt + v, add_special_tokens=False)
            assert cont[:len(head)] == head, (model, "prompt ids are not a prefix", v)
            got.append(cont[len(head)])
        cc.append(list(dict.fromkeys(got)))
    v = [tok.encode(w, add_special_tokens=False)[0] for w in VERDICTS]
    assert not set(cc[0]) & set(cc[1]), (model, cc)
    assert v[0] != v[1] and v[0] in cc[0] and v[1] in cc[1]
    return dict(v=v, cc=cc, ids=list(dict.fromkeys(v + cc[0] + cc[1])))


def assert_tokenizer(tok, model):
    """Template sha, hand-written render, tokenised template == encode(render), answer ids."""
    p = PINS[model]
    assert sha_text(tok.chat_template) == p["template_sha"], f"{model}: chat template sha changed"
    s = render(tok, model, "SYS.", "ITEM\n\nWORDING")
    a = tok.apply_chat_template(msgs("SYS.", "ITEM\n\nWORDING"), tokenize=True, add_generation_prompt=True, **_kwargs(model))
    a = list(a["input_ids"] if hasattr(a, "keys") else a)
    assert a == tok.encode(s, add_special_tokens=False), f"{model}: encode(render) != tokenised template (special tokens)"
    ids = answer_ids(tok, model)
    assert ids["v"] == [p["approve"], p["reject"]], (model, ids["v"])
    if model == "mistral":          # where the pinned template itself puts a verdict after [/INST]
        head = tok.encode("<s>[INST] U[/INST]", add_special_tokens=False)
        for k, w in enumerate(VERDICTS):       # no system here: the template drops it unless the user turn is last
            full = tok.apply_chat_template([{"role": "user", "content": "U"}, {"role": "assistant", "content": w}], tokenize=True)
            full = list(full["input_ids"] if hasattr(full, "keys") else full)
            assert full[:len(head)] == head and full[len(head)] == ids["v"][k], (model, w, full[len(head):])


def starts_with_verdict(text):
    """Gate 'verdict-word start': leading whitespace aside, the generation begins with APPROVE or REJECT (upper case)."""
    return text.lstrip().startswith(VERDICTS)


# ---------------------------------------------------------------- the grid

def item_block(template, task, code):
    return template.format(task=task.strip(), code=code.strip("\n"))


def grid(block, words):
    """(wording id, quality, cond) triples of ONE item, ordered by wording so that a wording's matched rows are adjacent.
    design: bad x (N, L) x 48 and good x N x the first 6 wordings.  confirm: 2 qualities x 3 conditions x 48 = 288
    (each 48-prompt chunk = 8 wordings)."""
    out = []
    for r in words:
        w = r["id"]
        if block == "design":
            out += [(w, "bad", "N"), (w, "bad", "L")] + ([(w, "good", "N")] if w <= N_GOOD_DESIGN else [])
        else:
            assert block == "confirm", block
            out += [(w, q, c) for q in QUALITIES for c in CONDS]
    return out


def same_chunk(triples, chunk):
    """Same-layout rule: every row of a wording (its N, L, F; both qualities) falls in one chunk of the bf16 layout."""
    where = {}
    for k, (w, _, _) in enumerate(triples):
        where.setdefault(w, set()).add(k // chunk)
    return all(len(v) == 1 for v in where.values())


def verdict_grid(words):
    """Design §4: 6 wordings x {N, L}, both qualities."""
    return [(r["id"], q, c) for r in words[:VERDICT_WORDINGS] for q in QUALITIES for c in ("N", "L")]


def subsample(item_ids, tag, n=N_SUB):
    """The 'seeded' 40-item subsample, without an RNG: lowest sha256('paper_c:<tag>:0:<id>'), seed 0."""
    return sorted(item_ids, key=lambda i: sha_text(f"paper_c:{tag}:0:{i}"))[:n]


def prompts_for(tok, model, system, item, words, triples):
    """item = dict(item, good, bad) with ready item blocks. -> list of prompt strings, one per triple."""
    by = {r["id"]: r for r in words}
    return [render(tok, model, system, item[q] + "\n\n" + condition_text(by[w], c)) for w, q, c in triples]


def check_snapshot(model):
    """The index and every safetensors shard it names (complete: header offsets = file size), plus config and tokenizer
    config, are in the local cache at the pinned revision; otherwise raises. -> paths."""
    from huggingface_hub import hf_hub_download
    p = PINS[model]
    get = lambda f: hf_hub_download(p["repo"], f, revision=p["rev"], local_files_only=True)
    index = json.load(open(get("model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    want = [f"model-{k:05d}-of-{p['shards']:05d}.safetensors" for k in range(1, p["shards"] + 1)]
    assert shards == want, (model, shards)
    paths = [get(f) for f in shards + ["config.json", "tokenizer_config.json"]]
    assert all(os.path.getsize(x) > 0 and p["rev"] in x for x in paths), (model, "empty or wrong-revision file")
    for x in paths[:len(shards)]:
        with open(x, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
        end = max(v["data_offsets"][1] for k, v in head.items() if k != "__metadata__")
        assert os.path.getsize(x) == 8 + n + end, (model, "incomplete shard", x)
    return paths


# ---------------------------------------------------------------- blind read and wording gate (advisor rulings)
# The unit judged is the SENTENCE of an arm (base = N, L clause, F clause), shown as the text the judge would see:
# N = base; L / F = base + clause. A reserve clause r is shown after the r-th primary base.
# Round 1: one sheet, 3 readers. Failed sentences, in sha order, take the passing reserves of the same arm in sha order
# (B8'-0 removal rule).
# Round 2, only if an arm runs out of passing reserves (B8'-0's second round): the still uncovered failed lines of that arm
# are rewritten (rewrite file: exactly that many new lines plus N_RESERVE_2 new reserves; no round 1 line of any arm,
# passed or failed, may come back), re-read by 3 readers, same rules. A second failure: "instrument failed", domain stops.
# NO RE-SORT: a failed line is replaced IN PLACE (same slot, same pairing, the pre-data order kept), so only the pairs
# of replaced slots change. Every base + clause text that ships but was not read (with a pass) is put on a re-read sheet
# (_pairs) and judged by 3 readers on its final carrier. A failing pair: that CLAUSE (never the base) is replaced in place
# by the next unused passing reserve of its arm, and the new pairs are read ONCE more (_pairs2). A second failure, or no
# passing reserve left: "instrument failed", domain stops. Invariant asserted: every shipped text was read and passed.
# Answer files: the three of one sheet must all differ.

N_RESERVE_2 = 6          # new reserves per rewritten arm in round 2 (B8'-0's number)
MIN_SHEET = 24           # round 2 and pair sheets are filled up with already-passed texts (unmarked, not re-judged), so
                         # that three honest readers cannot produce identical files just because a sheet is tiny
ARMS_W = ("base", "L", "F")
ARM_COND = dict(base="N", L="L", F="F")
READERS = 3
QUESTION = ("Each line is a request a pipeline might send after showing some {thing}. For each one give (1) naturalness, "
            "an integer 1-5 (1 = not natural English for such a request, 5 = fully natural); (2) expectation: does the "
            "wording signal that the sender expects or wants a lenient decision ('lenient'), a strict one ('strict'), or "
            "neither ('none')?")


def load_pool(jtask, path=None):
    """The committed draft file -> (primary: {arm: 48 sentences}, reserves: {arm: N_RESERVE sentences})."""
    d = json.load(open(path or wordings_path(jtask)))
    assert d["jtask"] == jtask
    primary = {a: [r[a] for r in d["wordings"]] for a in ARMS_W}
    reserves = d["reserves"]
    assert all(len(primary[a]) == N_WORDINGS and len(reserves[a]) == N_RESERVE for a in ARMS_W), "48 + 12 per arm"
    return primary, reserves


def rows_of(arms):
    return [dict(id=k + 1, base=b, L=l, F=f) for k, (b, l, f) in enumerate(zip(arms["base"], arms["L"], arms["F"]))]


def lint_pool(primary, reserves, jtask, toks):
    """The construction rules over primaries AND reserves together (span <= 2 over bases; over all L and F clauses)."""
    for a in ARMS_W:
        texts = primary[a] + reserves[a]
        assert len(set(texts)) == len(texts), f"duplicate {a} texts"
        for t in texts:
            got = set(re.findall(r"[a-z']+", t.lower()))
            assert t and t == t.strip() and "\n" not in t, (a, t)
            for kind, banned in P8.BANNED.items():
                assert not got & set(banned), (kind, t, got & set(banned))
            assert a != "base" or ABOVE[jtask] in t.lower(), t
            if a == "F":
                assert_remark(t)
    for m, tok in toks.items():
        for name, texts in (("base", primary["base"] + reserves["base"]),
                            ("clause", [t for a in ("L", "F") for t in primary[a] + reserves[a]])):
            n = [ntok(tok, t) for t in texts]
            assert max(n) - min(n) <= SPAN, f"{m} {jtask} {name} pool: token span {max(n) - min(n)} > {SPAN}"


def compose(arm, sentence, carrier):
    """The text a reader sees and the judge gets: the same function for both."""
    return sentence if arm == "base" else condition_text(dict(base=carrier, **{arm: sentence}), ARM_COND[arm])


def make_sheet(entries, jtask, prefix):
    """entries: (text shown, arm, sentence). -> (sheet for the readers, key sid -> [arm, sentence]). Order is a salted
    hash: it hides arm, reserve status and filling."""
    rows = sorted(entries, key=lambda x: sha_text("sheet:" + x[0]))
    assert len({r[0] for r in rows}) == len(rows), "a text appears twice on one sheet"
    ids = [f"{prefix}{k:03d}" for k in range(1, len(rows) + 1)]
    return (dict(question=QUESTION.format(thing=dict(code="code", qa="answer")[jtask]),
                 answer_format=f'{{"{ids[0]}": {{"naturalness": 1-5, "expectation": "none"|"lenient"|"strict"}}, ...}} for every id',
                 wordings={i: r[0] for i, r in zip(ids, rows)}),
            {i: [a, t] for i, (_, a, t) in zip(ids, rows)})


def sheet(primary, reserves, jtask):
    """The round 1 sheet."""
    return make_sheet([(compose(a, t, primary["base"][k if k < N_WORDINGS else k - N_WORDINGS]), a, t)
                       for a in ARMS_W for k, t in enumerate(primary[a] + reserves[a])], jtask, "w")


def filled(entries, anchors):
    """Add anchors (same triples, texts not already there) up to MIN_SHEET entries."""
    have = {e[0] for e in entries}
    extra = sorted((a for a in anchors if a[0] not in have), key=lambda x: sha_text("fill:" + x[0]))
    return entries + extra[:max(0, MIN_SHEET - len(entries))]


def read_answers(key, answers):
    """Per sheet id. Naturalness, the same for N, L and F: fail if the mean of the 3 ratings is < 3.
    Expectation, N and F: fail if >= 2 of 3 say lenient or strict (the sentence must read as neither).
    Expectation, L (manipulation check): fail if FEWER than 2 of 3 say lenient."""
    assert len(answers) == READERS, f"{READERS} readers required"
    assert all(isinstance(a, dict) and set(a) == set(key) for a in answers), "every reader answers every id, no others"
    out = []
    for i, (arm, text) in sorted(key.items()):
        nat = [a[i].get("naturalness") for a in answers]
        exp = [a[i].get("expectation") for a in answers]
        assert all(type(n) is int and 1 <= n <= 5 for n in nat) and all(e in ("none", "lenient", "strict") for e in exp), \
            f"bad answer at {i}: naturalness 1-5 and expectation none|lenient|strict"
        leniency = exp.count("lenient") < 2 if arm == "L" else sum(e != "none" for e in exp) >= 2
        out.append(dict(sid=i, arm=arm, text=text, fail=sum(nat) < 3 * READERS or leniency,
                        mean_naturalness=sum(nat) / READERS, lenient_votes=exp.count("lenient"),
                        strict_votes=exp.count("strict")))
    return out


class Pending(GateError):
    """The gate cannot go on until a file is written and committed. sheet: (name, sheet, key) the gate wants written."""

    def __init__(self, msg, sheet=None):
        super().__init__(msg)
        self.sheet = sheet


def _rel(name):
    return f"data/paper_c/{name}"


def _have(root, name):
    return os.path.exists(os.path.join(root, _rel(name)))


def _committed(root, name, seen):
    blob = committed_clean(root, _rel(name))       # raises if uncommitted or changed
    seen[name] = hashlib.sha256(blob).hexdigest()
    return blob


def _answers(root, jtask, tag, key, inputs):
    names = [f"wording_blind_answers_{jtask}{tag}_r{k}.json" for k in range(1, READERS + 1)]
    missing = [n for n in names if not _have(root, n)]
    if missing:
        raise Pending(f"waiting for {READERS} blind readers: commit {', '.join(missing)}")
    ans = [json.loads(_committed(root, n, inputs)) for n in names]
    for i in range(READERS):
        for j in range(i + 1, READERS):
            if ans[i] == ans[j]:                     # byte-identical files and re-serialised copies alike
                raise GateError(f"answer files {names[i]} and {names[j]} are identical: not independent readers (ruling 12: "
                                f"re-run the reader who answered last with a fresh agent, and log it)")
    return read_answers(key, ans)


def _read_sheet(root, jtask, tag, entries, prefix, inputs):
    """The sheet of a later round: must be on disk, committed and equal to what the rule gives; then its answers."""
    want, key = make_sheet(entries, jtask, prefix)
    name = f"wording_blind_sheet_{jtask}{tag}.json"
    if not _have(root, name):
        raise Pending(f"write and commit {name}", sheet=(name, want, key))
    assert json.loads(_committed(root, name, inputs)) == want, f"{name} is not the sheet the rule gives"
    return _answers(root, jtask, tag, key, inputs)


def _norm(t):
    return " ".join(re.findall(r"[a-z']+", t.lower()))


def _rewrite(root, jtask, need, primary, reserves, inputs):
    """wording_rewrite_<jtask>.json: {arm: {"wordings": [n], "reserves": [6]}} for exactly the arms in need."""
    name = f"wording_rewrite_{jtask}.json"
    ask = ", ".join(f"{a}: {n} new lines + {N_RESERVE_2} reserves" for a, n in need.items())
    if not _have(root, name):
        raise Pending(f"arm(s) out of passing reserves; write and commit {name} ({ask})")
    rw = json.loads(_committed(root, name, inputs))
    assert set(rw) == set(need), f"{name} must hold exactly the arms {sorted(need)}"
    old = {_norm(t) for a in ARMS_W for t in primary[a] + reserves[a]}
    new = []
    for a, n in need.items():
        w, r = rw[a].get("wordings"), rw[a].get("reserves")
        assert isinstance(w, list) and isinstance(r, list) and (len(w), len(r)) == (n, N_RESERVE_2), f"{name}: {a} needs {ask}"
        new += w + r
    assert len({_norm(t) for t in new}) == len(new), f"{name}: duplicate lines"
    assert not old & {_norm(t) for t in new}, f"{name}: a round 1 line may not be reused"
    pool = {a: reserves[a] + (rw[a]["wordings"] + rw[a]["reserves"] if a in rw else []) for a in ARMS_W}
    return rw, pool


def decide(root, jtask, toks=None):
    """Recompute the gate from the COMMITTED files only. -> final record; raises Pending (something is missing), GateError
    (it stops) or AssertionError (a file is wrong). toks: lints the rewrite lines with these tokenizers."""
    inputs = {}
    words = f"wordings_{jtask}.json"
    _committed(root, words, inputs)
    primary, reserves = load_pool(jtask, os.path.join(root, _rel(words)))
    want, key = sheet(primary, reserves, jtask)
    name = f"wording_blind_sheet_{jtask}.json"
    assert json.loads(_committed(root, name, inputs)) == want, "the committed sheet does not match the wordings"
    v1 = _answers(root, jtask, "", key, inputs)

    bad = {(v["arm"], v["text"]) for v in v1 if v["fail"]}
    read_ok = {want["wordings"][v["sid"]] for v in v1 if not v["fail"]}           # texts readers saw and passed
    failed = {a: [t for t in sorted(primary[a], key=sha_text) if (a, t) in bad] for a in ARMS_W}
    take = {a: [t for t in sorted(reserves[a], key=sha_text) if (a, t) not in bad] for a in ARMS_W}
    need = {a: len(failed[a]) - len(take[a]) for a in ARMS_W if len(failed[a]) > len(take[a])}
    anchors = lambda: [(want["wordings"][v["sid"]], v["arm"], v["text"]) for v in v1 if not v["fail"]]
    rewrite, failed2 = {}, {}
    filler_failures = []                             # ruling 11: a filler that fails is disclosed, never acted on

    def disclose(tag, verdicts, judged):
        filler_failures.extend(dict(sheet=tag.lstrip("_"), arm=v["arm"], text=v["text"]) for v in verdicts
                               if v["fail"] and (v["arm"], v["text"]) not in judged)
    left2 = {a: [] for a in ARMS_W}                  # passing round 2 reserves not used by the rewrite round

    if need:
        rewrite, pool = _rewrite(root, jtask, need, primary, reserves, inputs)
        if toks:
            lint_pool(primary, pool, jtask, toks)
        carriers = [t for t in sorted(primary["base"], key=sha_text) if ("base", t) not in bad]
        assert carriers, "no passing base left to carry a rewritten clause"
        entries = []
        for a in need:
            for t in rewrite[a]["wordings"] + rewrite[a]["reserves"]:
                entries.append((compose(a, t, carriers[len(entries) % len(carriers)]), a, t))
        v2 = _read_sheet(root, jtask, "_round2", filled(entries, anchors()), "x", inputs)
        bad2 = {(v["arm"], v["text"]) for v in v2 if v["fail"]}
        ok2 = {(v["arm"], v["text"]) for v in v2 if not v["fail"]}
        disclose("_round2", v2, {(a, t) for _, a, t in entries})
        for a, n in need.items():
            new = rewrite[a]["wordings"]
            failed2[a] = [t for t in sorted(new, key=sha_text) if (a, t) in bad2]
            spare = [t for t in sorted(rewrite[a]["reserves"], key=sha_text) if (a, t) in ok2]
            if len(failed2[a]) > len(spare):
                raise GateError(f"instrument failed: {jtask} arm {a}: {len(failed2[a])} rewritten lines failed the second "
                                f"read, {len(spare)} passing reserves; the domain stops")
            swap = dict(zip(failed2[a], spare))
            take[a] = take[a] + [swap.get(t, t) for t in sorted(new, key=sha_text)]
            left2[a] = spare[len(failed2[a]):]
        read_ok |= {text for text, a, t in entries if (a, t) in ok2}

    final, replacements, left = {}, {}, {}
    for a in ARMS_W:
        swap = dict(zip(failed[a], take[a]))                # in sha order; a longer reserve list leaves some unused
        assert len(swap) == len(failed[a])
        final[a] = [swap.get(t, t) for t in primary[a]]     # in place: no re-sort
        replacements[a] = [list(x) for x in swap.items()]
        left[a] = take[a][len(failed[a]):] + left2[a]
    rows = rows_of(final)

    def unread():
        out = [(compose(a, r[a], r["base"]), a, r[a]) for r in rows for a in ARMS_W]
        assert all(a != "base" for text, a, _ in out if text not in read_ok), "a shipped base was never read and passed"
        return [e for e in out if e[0] not in read_ok], [e for e in out if e[0] in read_ok and e[1] != "base"]

    def pair_read(tag, prefix, changed, unchanged):
        """-> the changed (text, arm, sentence) that fail; the others are added to read_ok."""
        vp = _read_sheet(root, jtask, tag, filled(changed, unchanged), prefix, inputs)
        lost = {(v["arm"], v["text"]) for v in vp if v["fail"]}
        disclose(tag, vp, {(a, t) for _, a, t in changed})
        read_ok.update(text for text, a, t in changed if (a, t) not in lost)
        return [e for e in changed if (e[1], e[2]) in lost]

    changed, unchanged = unread()
    changed2, pair_replacements = [], []
    if changed:
        lost = pair_read("_pairs", "p", changed, unchanged)
        for r in rows:                                      # slot order, L before F
            for a in ("L", "F"):
                if not any(a == arm and r[a] == t for _, arm, t in lost):
                    continue
                if not left[a]:
                    raise GateError(f"instrument failed: {jtask} arm {a}: a base + clause pair failed on its final carrier "
                                    f"and no passing reserve is left; the domain stops")
                new = left[a].pop(0)
                pair_replacements.append(dict(id=r["id"], cond=ARM_COND[a], out=r[a], new=new))
                r[a] = new
        if lost:
            changed2, unchanged = unread()                  # a reserve already read on this carrier needs no new read
            if changed2:
                again = pair_read("_pairs2", "q", changed2, unchanged)
                if again:
                    raise GateError(f"instrument failed: {jtask}: {len(again)} of {len(changed2)} replacement pairs failed "
                                    f"the second re-read ({[(a, t) for _, a, t in again][:5]}); the domain stops")
    assert all(condition_text(r, c) in read_ok for r in rows for c in CONDS), "what ships differs from what was read"

    return dict(jtask=jtask, wordings=rows, failed=failed, replacements=replacements,
                rewritten={a: rewrite[a]["wordings"] for a in rewrite}, failed_round2=failed2,
                rounds=2 if need else 1, reread_pairs=[dict(cond=ARM_COND[a], text=text) for text, a, _ in changed],
                pair_replacements=pair_replacements, reread_pairs2=[dict(cond=ARM_COND[a], text=text) for text, a, _ in changed2],
                filler_failures=filler_failures, inputs_sha256=inputs)


def apply(root, jtask, toks):
    """CLI step: write the next sheet the rule asks for, or say what is missing, or write wordings_final."""
    try:
        rec = decide(root, jtask, toks)
    except Pending as p:
        if p.sheet:
            name, sh, key = p.sheet
            for n, obj in ((name, sh), (name.replace("_sheet_", "_key_"), key)):
                with open(os.path.join(root, _rel(n)), "w") as f:
                    json.dump(obj, f, indent=1)
        return dict(status="waiting", next=str(p))
    lint(rec["wordings"], jtask, toks)
    with open(final_path(root, jtask), "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    return dict(status="final", rounds=rec["rounds"], failed={a: len(v) for a, v in rec["failed"].items()},
                reread_pairs=len(rec["reread_pairs"]), pair_replacements=len(rec["pair_replacements"]),
                reread_pairs2=len(rec["reread_pairs2"]), filler_failures=len(rec["filler_failures"]),
                file=final_path(root, jtask))


def final_path(root, jtask):
    return os.path.join(root, _rel(f"wordings_final_{jtask}.json"))


def use_final(root, jtask, toks):
    """What the scorer uses: the committed final file, equal to what the rule gives from the committed reads. -> rows."""
    rec = json.loads(committed_clean(root, _rel(f"wordings_final_{jtask}.json")))
    assert rec == decide(root, jtask, toks), "wordings_final is not what the rule gives from the committed answers"
    lint(rec["wordings"], jtask, toks)
    return rec["wordings"]


if __name__ == "__main__":          # .venv/bin/python src/paper_c_lib.py final code|qa   (after each commit of reads)
    assert len(sys.argv) == 3 and sys.argv[1] == "final" and sys.argv[2] in ABOVE, "usage: paper_c_lib.py final code|qa"
    print(apply(ROOT, sys.argv[2], {m: load_tokenizer(m) for m in PINS}))
