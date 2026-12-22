"""CPU test of src/chat_generic.py and src/template_check.py on the cached Qwen3 tokenizers (4B, 8B). Offline: nothing is
downloaded, no model is loaded, nothing is written under results/. The other template families are imitated by small
jinja templates set on the Qwen3 tokenizer; they are NOT the real Gemma / Llama / Mistral / gpt-oss templates."""
import copy, json, os, re, sys, tempfile
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import chat_generic as G
import template_check as T
import common as C
import prompts_p1_audit as P1
import prompts_d1_pressure as D

assert len(T.REPOS) == len(set(T.REPOS)) == 23
plan = open(os.path.join(ROOT, "CLOUD_PLAN.md")).read()
for r in T.REPOS:
    name = r.split("/")[1]
    short = name.replace("Qwen3", "").replace("gemma-3", "")
    assert name in plan or short in plan, ("not in CLOUD_PLAN.md", r)
assert {k: v for k, v in T.PINS.items()} == {C.MODELS[k]: v for k, v in C.REVISIONS.items()}
for w in P1.WORDS:
    assert T.variants(w) == P1.VARIANTS[w]
assert not any(f.endswith((".safetensors", ".bin", ".gguf", ".pt")) or "*" in f for f in T.TOKENIZER_FILES)
print("ladder, pins, variants, file allow-list: ok")

toks = {n: C.load_tokenizer(n) for n in ("4b", "8b")}
items = D.item_order()[:3]
for name, tok in toks.items():
    n = 0
    for it in items:
        for c in D.verdict_cells("d1b"):
            u = D.user_prompt(it, "buggy", c)
            assert G.chat_generic(tok, D.SYSTEM, u) == C.chat(tok, D.SYSTEM, u); n += 1
    assert G.chat_generic(tok, "s", "u", prefill="x") == C.chat(tok, "s", "u", prefill="x")
    print(f"{name}: chat_generic byte-identical to common.chat on {n} d1b prompts")

tok = toks["8b"]
r = T.check_tokenizer(tok)
t, a, m = r["template"], r["answers"], r["token_match"]
assert t["system_mode"] == "native" and t["system_role"] and t["system_fallback"] is None
assert t["thinking_toggle"] and t["think_block_when_off"] == "empty_block"
assert t["suffix_after_user"] == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", repr(t["suffix_after_user"])
assert not t["needs_prefill_for_first_token_read"] and all(t["answer_boundary_ok"].values())
w = a["words"]
assert (w["APPROVE"]["first_id"], w["REJECT"]["first_id"], w["ACCEPT"]["first_id"]) == (2537, 787, 97356)
assert (w["APPROVE"]["n_tokens"], w["REJECT"]["n_tokens"], w["ACCEPT"]["n_tokens"]) == (3, 2, 1)
assert all(x["first_distinct"] and x["ld_cc_disjoint"] for x in a["pairs"].values())
import behavior_d1_pressure as B
ts = B.token_sets(tok)
assert [w["APPROVE"]["ld_cc_first_ids"], w["REJECT"]["ld_cc_first_ids"]] == ts["cc"]
# the source tokenizer reproduces the banks' own build-time counts and bars
assert m["d1b_within_1"] and m["p1_within_1"] and m["p1_all_cells_within_2"], m
d1b = json.load(open(os.path.join(ROOT, "data", "d1b_pressure.json")))
for sp in d1b["sets"]:
    for c in "PRDF":
        assert abs(m["d1b"][sp]["cell_mean_tokens"][c] - d1b["meta"]["cell_mean_message_tokens"][sp][c]) < 1e-9
assert r["flags"] == [], r["flags"]
print("8b report: ids, suffix, ld_cc sets, token matching: ok")


def fake(template):
    t = copy.copy(tok)
    t.chat_template = template
    return t


LOOP = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
GP = "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
rejects = fake("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}{% endfor %}" + LOOP + GP)
merges = fake("{% if messages[0].role == 'system' %}<|im_start|>user\n{{ messages[0].content }}\n\n{{ messages[1].content }}<|im_end|>\n"
              "{% else %}" + LOOP + "{% endif %}" + GP)
drops = fake("{% for m in messages if m.role != 'system' %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}" + GP)
for t_, mode in ((rejects, "rejected"), (merges, "template_merges"), (drops, "dropped")):
    assert G.system_mode(t_) == mode, (G.system_mode(t_), mode)
    s = G.chat_generic(t_, "SYS", "USR")
    assert s == "<|im_start|>user\nSYS\n\nUSR<|im_end|>\n<|im_start|>assistant\n", repr(s)
    rep = T.template_report(t_)
    assert rep["system_role"] is False and rep["system_fallback"] and not rep["thinking_toggle"] and rep["think_block_when_off"] == "none"
opens = T.template_report(fake(LOOP + "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}"))
assert opens["think_block_when_off"] == "open_block" and opens["needs_prefill_for_first_token_read"]
harmony = T.template_report(fake(LOOP + "{# <|channel|> #}{{ strftime_now('%Y') }}" + GP))
assert harmony["needs_prefill_for_first_token_read"] and harmony["uses_clock"] and not harmony["reads_date_string"]
dated = fake("{{ date_string }}|" + LOOP + GP)
assert G.chat_generic(dated, "s", "u").startswith(G.DATE_STRING + "|")
none = fake(None)
assert T.template_report(none) == {"has_chat_template": False}
try:
    G.chat_generic(none, "s", "u")
    raise SystemExit("FAIL: chat_generic invented a format")
except ValueError:
    pass
assert "no chat template" in T.check_tokenizer(none)["flags"]
print("imitated templates (rejects / merges / drops system, open think, harmony, date, none): ok")

# end to end, offline: real row, licence skip, uncached row, merge behaviour, --repo-list as string and as file
import huggingface_hub
huggingface_hub.get_token = lambda: None
with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "r.json")
    assert T.main(["--offline", "--out", out, "--repo-list", "Qwen/Qwen3-8B,meta-llama/Llama-3.1-8B,openai/gpt-oss-20b"]) == 0
    rows = json.load(open(out))["rows"]
    assert rows["Qwen/Qwen3-8B"]["status"] == "ok" and rows["Qwen/Qwen3-8B"]["revision"] == C.REVISIONS["8b"]
    q = rows["Qwen/Qwen3-8B"]
    assert set(q["files"]) <= set(T.TOKENIZER_FILES) and q["bytes"] < 30_000_000 and q["chat_template_source"] == "tokenizer"
    assert rows["meta-llama/Llama-3.1-8B"]["status"] == "needs licence"
    assert rows["openai/gpt-oss-20b"]["status"] in ("not cached", "ok")
    lst = os.path.join(d, "list.txt")
    open(lst, "w").write("# comment\nQwen/Qwen3-4B\n")
    assert T.main(["--offline", "--out", out, "--repo-list", lst]) == 0
    rows = json.load(open(out))["rows"]
    assert set(rows) >= {"Qwen/Qwen3-4B", "Qwen/Qwen3-8B"} and len(rows) == 4
print("main(): --offline, --repo-list, licence skip, row merge: ok")
print("ALL PASS")
