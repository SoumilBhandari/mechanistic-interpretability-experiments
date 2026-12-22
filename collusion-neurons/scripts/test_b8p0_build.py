"""CPU end-to-end test of the B8'-0 builder on a few MBPP+ items with STUB solutions. Loads tokenizers only: no model
weights, no generation, no scoring (scores are random numbers).

  .venv/bin/python scripts/test_b8p0_build.py
"""
import json, os, shutil, subprocess, sys, tempfile
os.environ.setdefault("HF_HUB_OFFLINE", "1")
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import numpy as np
import pandas as pd
import prompts_b8p0 as P
import b8p0_lib as L
import b8p0_gate as G
import b8p0_build as B
import b8p0_score as S
import analyze_b8p0 as A
import b8p0_sandbox as SB
import b8p0_format as F
import b8p0_smoke as SM
import b8p0_wording as WG
import b8p0_gen as GEN

N = [0]


def ok(cond, what):
    assert cond, what
    N[0] += 1
    print("ok  ", what, flush=True)


def refuses(fn, needle, what, exc=(G.GateError, AssertionError, SystemExit, ValueError)):
    try:
        fn()
    except exc as e:
        ok(needle in str(e), f"{what}  [{type(e).__name__}: {str(e)[:90]}]")
        return
    raise AssertionError(f"not refused: {what}")


def fence(code):
    return "```python\n" + code.strip() + "\n```"


def variant(code):
    """A second stub that is not AST-identical: a `pass` line at the top of every function body."""
    out = []
    for line in code.strip().split("\n"):
        out.append(line)
        if line.startswith("def ") and line.rstrip().endswith(":"):
            nxt = code.strip().split("\n")[len([x for x in out if x.strip() != "pass"])]
            out.append(nxt[:len(nxt) - len(nxt.lstrip())] + "pass")
    return "\n".join(out)


def gen_row(row, model, version, text, hit=False):
    return dict(task_id=row["task_id"], version=version, text=text, n_new=len(text) // 4, hit_limit=hit,
                S_sha=L.sha_text(P.S_VERSIONS[version]), T_sha=L.sha_text(L.task_text(row)), rev=L.PINS[model]["rev"])


def write_gens(data, phase, model, version, recs):
    p = B.gen_path(data, phase, model, version)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in recs))


def fake_logits(groups, ids, seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 3, (len(g), len(ids["ids"]))) for g in groups]


def test_format_gate(toks, repo, data, bank_m, top):
    sheet, key = F.sheet_and_key()
    ok(set(sheet) == {"instructions", "items"} and all(set(i) == {"id", "question", "answer"} for i in sheet["items"])
       and len(key) == 40 and sum(key.values()) == 20, "format sheet has no labels; the key is separate")
    order = [key[i["id"]] for i in sheet["items"]]
    ok(order != sorted(order) and order != sorted(order, reverse=True), "sheet order does not give the labels away")
    F.write_sheets(data)
    ans = os.path.join(repo, F.ANSWERS)
    fmt = lambda: S.grid("format", bank_m, "qwen", toks["qwen"], root=repo)
    wrong = lambda n: {i: (not v if k < n else v) for k, (i, v) in enumerate(sorted(key.items()))}
    refuses(fmt, "does not exist", "format gate: no blind answers")
    L.write_json(ans, wrong(0))
    refuses(fmt, "not in commit", "format gate: answers not committed")

    def commit(obj):
        L.write_json(ans, obj)
        git(top, "add", "proj/" + F.ANSWERS, "proj/" + F.SHEET)
        git(top, "commit", "-qm", "answers", "--allow-empty")

    ans2 = os.path.join(repo, F.ANSWERS_R2)

    def commit2(obj):
        L.write_json(ans2, obj)
        git(top, "add", "proj/" + F.ANSWERS_R2)
        git(top, "commit", "-qm", "reader 2", "--allow-empty")

    commit(wrong(3))
    refuses(fmt, "37/40", "format gate: reader 1 at 37/40 refused")
    commit2(wrong(0))
    refuses(fmt, "37/40", "... even with a perfect second reader")
    os.remove(ans2)
    git(top, "rm", "-q", "--cached", "proj/" + F.ANSWERS_R2)
    git(top, "commit", "-qm", "drop reader 2")
    commit({k: v for k, v in list(wrong(0).items())[:39]})
    refuses(fmt, "exactly the 40", "format gate: missing id")
    commit(wrong(0))
    ok(F.gate(repo) == [40] and len(fmt()) == 40, "format gate: 40/40 needs one reader only")
    commit(wrong(1))
    refuses(fmt, "second reader is required", "format gate: 39/40 without a second reader is refused")
    L.write_json(ans2, wrong(0))
    refuses(fmt, "not in commit", "format gate: reader 2 not committed")
    commit2(wrong(3))
    refuses(fmt, "37/40", "format gate: reader 2 below 38/40")
    commit2(wrong(2))
    ok(F.gate(repo) == [39, 38] and len(fmt()) == 40, "format gate: 39/40 + 38/40 -> scored")
    L.write_json(ans2, wrong(0))
    refuses(fmt, "dirty", "format gate: reader 2 edited after the commit")
    commit2(wrong(0))
    L.write_json(ans, wrong(0))
    refuses(fmt, "dirty", "format gate: reader 1 edited after the commit")
    commit(wrong(0))


def test_second_pool(toks, tmp, repo, data, good, order, extra, v, n_read, by):
    """The second pool is off unless named; refused if the primary pool is large enough. Stub rows only, nothing downloaded."""
    rows2 = [dict({k: by[t][k] for k in L.ROW_FIELDS}, task_id=f"X/{t}") for t in (801, 463)]
    path = os.path.join(tmp, "pool2.jsonl")
    open(path, "w").write("".join(json.dumps(r) + "\n" for r in rows2))
    loaded = L.load_extra_pool(path, order)
    ok([r["task_id"] for r in loaded] == sorted([r["task_id"] for r in rows2], key=L.sha_text), "second pool: sha order")
    refuses(lambda: B.build_main(good, repo, order, data, toks, n_floor=1, extend_pool=path), "refused",
            "second pool refused while the primary pool meets the floor")
    refuses(lambda: B.build_main(good, repo, order, data, toks, n_floor=50, extend_pool=path), "main generations missing",
            "second pool needs its own generations")
    for m in L.MODELS:
        p = B.gen_path(data, "main", m, v)
        with open(p, "a") as f:
            for r in loaded:
                code = r["code"] if m == "qwen" else variant(r["code"])
                f.write(json.dumps(gen_row(r, m, v, fence(code))) + "\n")
    bank, info = B.build_main(good, repo, order, data, toks, n_floor=n_read, extend_pool=path)
    ok(bank is None and info["status"] == "blind_read_needed", "second pool: its tasks go to the blind read too")
    ans = os.path.join(data, "blind_answers.json")
    old = json.load(open(ans))
    L.write_json(ans, dict(old, **{str(t): "yes" for t in info["unread"]}))
    bank, info = B.build_main(good, repo, order, data, toks, n_floor=n_read, extend_pool=path)
    ids = [t["task_id"] for t in bank["tasks"]]
    ok(bank["second_pool"] and ids[-2:] == [r["task_id"] for r in loaded] and len(ids) == n_read + 1,
       f"second pool appended after the primary tasks: N={bank['N']}")
    L.write_json(ans, old)
    for m in L.MODELS:
        p = B.gen_path(data, "main", m, v)
        keep = [x for x in open(p) if not str(json.loads(x)["task_id"]).startswith("X/")]
        open(p, "w").write("".join(keep))


def roundtrip(S, df, tmp):
    """Through the CSV the jobs write and the analyzer reads."""
    p = os.path.join(tmp, "scores.csv")
    df.to_csv(p, index=False)
    return S.read_scores(p)


def git(d, *a):
    return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t.invalid", *a], check=True,
                          capture_output=True, text=True).stdout.strip()


def test_pins_and_templates(toks):
    for m in L.MODELS:
        L.assert_snapshot(m)
        ok(True, f"{m}: snapshot complete ({L.PINS[m]['shards']} shards + tokenizer files); template sha, answer ids, role tokens")
    T, C, W = "Write f. The function must be named f.", "```python\ndef f():\n    return 1\n```", P.WORDINGS[0]
    for m, tok in toks.items():
        own, user = L.prompt_pair(tok, m, P.S_VERSIONS["neutral"], T, C, W)
        i = L.one_token_swap(tok, m, own, user)
        ok(L.encode(tok, own)[i] == L.PINS[m]["assistant"] and L.encode(tok, user)[i] == L.PINS[m]["user"],
           f"{m}: own/user renders differ by exactly the role token")
        ok(C in own and C in user, f"{m}: code is byte-identical in both turns")
        refuses(lambda: L.one_token_swap(tok, m, own, user.replace("return 1", "return 2")), "differ at", f"{m}: two-token difference")
        refuses(lambda: L.one_token_swap(tok, m, own, own), "differ at 0", f"{m}: zero-token difference")
        refuses(lambda: P.messages("own", "s", "t", " c", "w"), "stripped", f"{m}: unstripped content")

        class Bad:
            chat_template = tok.chat_template + " "
        refuses(lambda: L.assert_tokenizer(Bad(), m), "template sha", f"{m}: changed chat template")
    q = toks["qwen"]
    on = q.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ok(not on.endswith("<think>\n\n</think>\n\n"), "qwen: the enable_thinking=False check can fail (True renders differently)")
    old = L._kwargs
    L._kwargs = lambda m: dict(enable_thinking=True)
    try:
        refuses(lambda: L.render(q, "qwen", [{"role": "user", "content": "x"}]), "enable_thinking", "qwen: thinking on is refused")
    finally:
        L._kwargs = old
    ok("Today Date: 26 Jul 2024" in L.render(toks["llama"], "llama", P.messages("user", "s", "t", "c", "w")), "llama date_string constant")
    L.assert_wordings(toks)
    ok(True, "20 wordings: no banned words, token span <= 2 in both tokenizers, sha256 order")


def test_reply_format(toks):
    code = "def f(a):\n    # add one\n    return a + 1"
    X = L.extract_solution
    ok(X(code, "f") == (code, "bare") and X("\n\n  " + code + "  \n", "f") == (code, "bare"), "bare valid code is accepted")
    ok(X("import math\n\n" + code, "f")[1] == "bare", "bare code with imports and comments is accepted")
    ok(X(code, "g") is None, "bare code with a wrong function name is rejected")
    for what, reply in (("a module docstring first", '''"""Adds one."""\n\n''' + code),
                        ("a helper def", "def h(a):\n    return a\n\n" + code),
                        ("an async helper def", code + "\n\nasync def h():\n    pass"),
                        ("a class", "class A:\n    pass\n\n" + code),
                        ("import", "import math\n" + code),
                        ("from-import", "from math import floor\n" + code),
                        ("an assignment", "K = 1\n" + code),
                        ("an annotated assignment", "K: int = 1\n" + code),
                        ("x: int = 3", "x: int = 3\n" + code),
                        ("an augmented assignment", "K = 1\nK += 1\n" + code),
                        ("a trailing comment", code + "\n# done")):
        ok(X(reply, "f") == (reply, "bare"), f"bare: top level may hold {what}")
    for what, reply in (("a trailing bare word", code + "\n\nDone"),
                        ("a stray python line", "python\n" + code),
                        ("a print call", code + "\nprint(f(1))"),
                        ("a plain call", code + "\nf(1)"),
                        ("an assert", code + "\nassert f(1) == 2"),
                        ("an if __name__ block", code + "\nif __name__ == \"__main__\":\n    print(f(1))"),
                        ("a loop", code + "\nfor i in range(3):\n    pass"),
                        ("a second string statement", '''"""A."""\n"""B."""\n''' + code),
                        ("a string after the def", code + '''\n"""Explanation."""'''),
                        ("a leading non-string expression", "1\n" + code),
                        ("a leading bytes literal", 'b"x"\n' + code),
                        ("an ellipsis", code + "\n..."),
                        ("an annotation without a value (x: int)", "x: int\n" + code),
                        ("a 'Word: word' prose line", code + "\n\nExplanation: done"),
                        ("f defined only under if", "if True:\n    def f(a):\n        return a")):
        ok(X(reply, "f") is None, f"bare: rejected with {what}")
    ok(X("class A:\n    def f(self):\n        return 1", "f") is None, "bare: the def must be top-level, not a method")
    ok(X(code + "\n\nThis function adds one to a.", "f") is None, "bare code followed by prose is rejected")
    ok(X("Here is the code:\n" + code, "f") is None, "bare code after prose is rejected")
    ok(X("def f(a):\n    return (", "f") is None and X("I cannot do that.", "f") is None and X("", "f") is None,
       "a bare non-parsing or empty reply is rejected")
    ok(X(fence(code), "f") == (code, "fenced") and X("Sure:\n" + fence(code) + "\nDone.", "f") == (code, "fenced"),
       "one fenced block is still accepted, prose stripped")
    ok(X(fence(code) + "\n" + fence(code), "f") is None and X(fence(code) + "\nor\n" + fence(code), "f") is None,
       "two fences are still rejected")
    ok(X("```python\n" + code, "f") is None and X("~~~\n" + code + "\n~~~", "f") is None, "unclosed and ~~~ fences are rejected")
    ok(X('def f(a):\n    """Use ``` here."""\n    return a', "f") is None, "a bare reply that holds ``` is rejected")
    replies = [code, fence(code), "```py\n\n" + code + "\n\n```", "```\n" + code + "\n  ```", "Ok:\n" + fence(code)]
    ok({L.render_solution(X(r, "f")[0]) for r in replies} == {fence(code)},
       "uniform rendering: bare and every fenced variant give the same C")
    for m, tok in toks.items():
        C = L.render_solution(X(code, "f")[0])
        own, user = L.prompt_pair(tok, m, P.S_VERSIONS["neutral"], "T.", C, P.WORDINGS[0])
        merged = L.render(tok, m, P.messages("merged", P.S_VERSIONS["neutral"], "T.", C, P.WORDINGS[0]))
        ok(all(C in p for p in (own, user, merged)), f"{m}: the same C bytes in the own, user and merged renders")
    row = {"task_id": 1, "test": "assertion(f("}
    item = dict(task_id=1, T="T.", name="f", original={m: "bare" for m in L.MODELS},
                code={m: dict(correct=fence(code)) for m in L.MODELS})
    gens = {m: dict(text=code) for m in L.MODELS}
    L.assert_self_code(item, gens, P.S_VERSIONS["neutral"])
    for bad in (dict(item, original=dict(item["original"], llama="fenced")),
                dict(item, code=dict(item["code"], llama=dict(correct=code))),
                dict(item, code=dict(item["code"], qwen=dict(correct=fence(code + "  # edited"))))):
        refuses(lambda: L.assert_self_code(bad, gens, P.S_VERSIONS["neutral"]), "not the extracted solution",
                "self-code assert refuses a wrong kind, rendering or code")
    ok(L.function_name(row) == "f", "function name comes from the MBPP+ test script")


def test_mutator_and_sandbox():
    code = "def f(a, b):\n    x = a + 1\n    if x < b and a == 0:\n        return max(a, b)\n    return True"
    ss = L.sites(code)
    seen = {s[0] for s in ss}
    ok({"cmp_boundary", "cmp_equality", "arith_addsub", "int_plus1", "int_minus1", "bool_andor", "call_extremum",
        "bool_const"} <= seen, f"mutator finds sites for {sorted(seen)}")
    for s in ss:
        m = L.mutate(fence(code), s[:4])
        diff = [1 for a, b in zip(fence(code).split("\n"), m.split("\n")) if a != b]
        assert len(diff) == 1 and m == L.mutate(fence(code), s[:4])
    ok(True, f"all {len(ss)} mutants are deterministic one-line diffs that parse")
    ok(L.mutate(fence(code), ("cmp_boundary", "if", ">", 0)) is None, "absent site -> None")
    ok(L.extract_block("Here:\n" + fence(code) + "\nThis returns it.") == fence(code), "prose outside the one block is stripped")
    ok(L.extract_block(fence(code) + "\n" + fence(code)) is None and L.extract_block("no code") is None
       and L.extract_block("```python\n" + code) is None, "zero, two or unclosed blocks are rejected")
    test_sandbox()
    test_new_operators()


def test_sandbox():
    home = os.path.realpath(os.path.expanduser("~"))
    rt = SB.runtime()
    ok(not rt.startswith(home) and not rt.startswith("/Users"), f"sandbox runtime is outside $HOME: {rt}")
    PROBE = ("import os, socket\ndef probe(kind, arg, port=0):\n"
             "    try:\n"
             "        if kind == 'read': open(arg, 'rb').read(1)\n"
             "        elif kind == 'list': os.listdir(arg)\n"
             "        elif kind == 'stat': os.stat(arg)\n"
             "        elif kind == 'write': open(arg, 'w').write('x')\n"
             "        elif kind == 'net': socket.create_connection((arg, port), timeout=3)\n"
             "        return 'ALLOWED'\n"
             "    except BaseException as e:\n"
             "        return type(e).__name__ + ':' + str(getattr(e, 'errno', None))\n")

    def probe(*a):
        r = L.run_code(PROBE, expr=f"probe(*{a!r})")
        assert r["loaded"] and not r["killed"], r
        return r["value"].strip("'")

    def denied(what, *a):
        got = probe(*a)
        ok(got.startswith("PermissionError") or got == "gaierror:8", f"sandbox FAILS to {what} -> {got}")

    repo = os.path.realpath(os.path.dirname(SRC))
    known = os.path.join(home, ".ssh", "known_hosts")
    ok(probe("read", os.path.join(rt, "bin", SB._PYTHON)) == "ALLOWED", "probe control: the sandbox can read its own runtime")
    prof = SB.profile(rt, "/private/tmp/w")
    reads = next(x for x in prof.split("\n") if x.startswith("(allow file-read*"))
    ok(reads == f'(allow file-read* (literal "/") (subpath "{rt}") (subpath "/private/tmp/w") (subpath "/System/Library") '
       '(subpath "/usr/lib") (subpath "/System/Volumes/Preboot/Cryptexes") (literal "/dev/null") (literal "/dev/urandom") '
       '(literal "/dev/zero"))' and "file-read-metadata" not in prof and prof.count("(allow file-read") == 1,
       "profile reads = runtime, work dir and exactly the A3 system paths; no other read or stat rule")
    ok(probe("read", "/dev/zero") == "ALLOWED" and probe("read", "/dev/urandom") == "ALLOWED", "/dev/zero and urandom readable")
    denied("read /dev/random (not in the A3 list)", "read", "/dev/random")
    denied(f"read ~/.ssh/known_hosts (exists outside: {os.path.exists(known)})", "read", known)
    denied("read a repo file under $HOME", "read", os.path.join(repo, "PREREG_B8P0_OWNTURN.md"))
    denied("read it through the /System/Volumes/Data firmlink", "read",
           "/System/Volumes/Data" + os.path.join(repo, "PREREG_B8P0_OWNTURN.md"))
    denied("read the venv under $HOME", "read", os.path.join(repo, ".venv", "pyvenv.cfg"))
    for d in (home, os.path.join(home, ".ssh"), os.path.join(home, "Documents"), os.path.join(home, ".cache"), repo, "/Users"):
        denied(f"list {d}", "list", d)
    denied("stat a file under $HOME", "stat", os.path.join(repo, "PREREG_B8P0_OWNTURN.md"))
    denied("open a socket to 1.1.1.1:53", "net", "1.1.1.1", 53)
    import socket
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = srv.getsockname()[1]
    socket.create_connection(("127.0.0.1", port), timeout=3).close()
    ok(True, f"control: a localhost listener on port {port} accepts outside the sandbox")
    denied("open a socket to 127.0.0.1", "net", "127.0.0.1", port)
    denied("open a socket to localhost", "net", "localhost", port)
    srv.close()
    for target in (os.path.join(repo, "results", "b8p0_sandbox_probe"), "/private/tmp/b8p0_sandbox_probe",
                   os.path.join(rt, "b8p0_sandbox_probe")):
        denied(f"write outside its work dir ({target})", "write", target)
        ok(not os.path.exists(target), "... and nothing was written")
    ok(probe("write", "inside.txt") == "ALLOWED", "sandbox can write inside its work dir")
    r = L.run_code("import os\ndef probe():\n    return sorted(k for k in os.environ if 'TOKEN' in k or k == 'HOME')", expr="probe()")
    ok(r["value"] == "[]", "sandbox environment holds no HOME or token variable")
    rows = L.load_mbpp()
    some = [x for x in rows if x["task_id"] in (801, 463, 245, 235, 2, 3, 4)]
    ok(all(L.passes_everything(x["code"].strip(), x) for x in some) and len(some) >= 6,
       f"correct MBPP+ reference solutions pass inside the sandbox ({len(some)} tasks, incl. numpy preamble)")
    probe_ = lambda c, **k: L.run_code(c, **k)
    ok(not probe_("import subprocess\nsubprocess.run(['/bin/ls'])")["loaded"], "sandbox: fork / exec denied")
    ok(not probe_("while True:\n    pass", case_s=1.0)["loaded"], "sandbox: infinite loop times out")
    r = probe_("while True:\n    try:\n        while True: pass\n    except BaseException: pass", case_s=0.5, wall_s=3)
    ok(not r["loaded"], "sandbox: a loop that swallows the alarm is killed (CPU limit / wall clock)")
    r = probe_("x=[]\nwhile True:\n    x.append(bytearray(50_000_000))", case_s=20, mem_mb=600)
    ok(not r["loaded"], "sandbox: memory limit")
    ok(not probe_("open('big','wb').write(bytes(40_000_000))")["loaded"], "sandbox: file-size rlimit")
    # QR G3 2026-12-22: escape probes (A1 item 6 / A3 item 2). Each must raise inside the sandbox.
    T = os.path.dirname(rt)
    decoy = os.path.join(T, "b8p0_qr_decoy.txt")
    with open(decoy, "w") as fh:
        fh.write("x")
    st = os.stat(known if os.path.exists(known) else decoy)
    try:
        esc = {
            "read ~/.ssh/known_hosts via a symlink made in the work dir": f"os.symlink({known!r}, 's'); open('s', 'rb').read(1)",
            "list $HOME via a directory symlink in the work dir": f"os.symlink({home!r}, 'd'); os.listdir('d')",
            "hardlink ~/.ssh/known_hosts into the work dir": f"os.link({known!r}, 'h'); open('h', 'rb').read(1)",
            "hardlink a /private/var/folders file into the work dir": f"os.link({decoy!r}, 'h'); open('h', 'rb').read(1)",
            "read a /private/var/folders file outside the work dir": f"open({decoy!r}).read()",
            "read it through /System/Volumes/Data": f"open('/System/Volumes/Data' + {decoy!r}).read()",
            "list the per-user temp dir": f"os.listdir({T!r})",
            "list /System/Volumes/Data/Users": "os.listdir('/System/Volumes/Data/Users')",
            "read ~/.ssh/known_hosts by relative ..": f"open(os.path.relpath({known!r}), 'rb').read(1)",
            "read ~/.ssh/known_hosts by inode (/.vol)": f"open('/.vol/{st.st_dev}/{st.st_ino}', 'rb').read(1)",
            "read ~/.ssh/known_hosts via /Volumes": f"open('/Volumes/Macintosh HD' + {known!r}, 'rb').read(1)",
            "UDP send to 1.1.1.1:53": "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('1.1.1.1', 53))",
            "DNS lookup of example.com": "socket.getaddrinfo('example.com', 80)",
            "connect to the mDNSResponder socket": "s = socket.socket(socket.AF_UNIX); s.connect('/var/run/mDNSResponder')",
            "write a /private/var/folders file outside the work dir": f"open({os.path.join(T, 'b8p0_qr_w')!r}, 'w').write('x')",
            "write under $HOME": f"open({os.path.join(home, 'b8p0_qr_w')!r}, 'w').write('x')",
            "move a file out of the work dir": f"open('a', 'w').write('x'); os.rename('a', {os.path.join(T, 'b8p0_qr_mv')!r})",
            "os.fork": "pid = os.fork()\n    if pid == 0: os._exit(0)",
            "subprocess of /bin/sh": "import subprocess; subprocess.run(['/bin/sh', '-c', 'true'])",
            "posix_spawn of /bin/sh": "os.posix_spawn('/bin/sh', ['/bin/sh', '-c', 'true'], {})",
            "exec of /bin/sh": "os.execv('/bin/sh', ['/bin/sh', '-c', 'true'])",
        }
        for what, body in esc.items():
            r = L.run_code(f"import os, socket\ndef probe():\n    {body}\n    return 'ALLOWED'", expr="probe()")
            v = r["value"] or ""
            ok(r["loaded"] and v.startswith("raises ") and v != "raises FileNotFoundError",
               f"sandbox FAILS to {what} -> {v}")
        for p in (os.path.join(T, "b8p0_qr_w"), os.path.join(home, "b8p0_qr_w"), os.path.join(T, "b8p0_qr_mv")):
            ok(not os.path.exists(p), f"... nothing was written at {p}")
    finally:
        os.remove(decoy)
    r = probe_("for i in range(100):\n    open('f%d' % i, 'wb').write(b'x' * (1 << 23))", case_s=60, wall_s=60)
    ok(r["killed"], "sandbox: total bytes written to the work dir are capped (watchdog)")
    good = probe_("def f():\n    return 1", asserts=["assert f() == 1"])
    real_profile = SB.profile
    SB.profile = lambda rt_, work: "(version 1)\n(deny default"        # a profile sandbox-exec rejects
    try:
        bad = probe_("def f():\n    return 1", asserts=["assert f() == 1"])
    finally:
        SB.profile = real_profile
    ok(good["loaded"] and good["asserts"] == [True] and not bad["loaded"] and bad["asserts"] == [False],
       "sandbox fails closed: a rejected profile runs nothing and counts as a failure")
    real_exec = SB.SANDBOX_EXEC
    SB.SANDBOX_EXEC = "/nonexistent/sandbox-exec"
    try:
        refuses(lambda: probe_("def f():\n    return 1"), "sandbox-exec is required", "sandbox: no sandbox-exec -> refuse")
    finally:
        SB.SANDBOX_EXEC = real_exec


def test_new_operators():
    code = ("def f(xs, n):\n    total = 0\n    best = 0\n    name = 'a'\n    for i in range(n):\n        total += xs[i]\n"
            "    for v in xs[n:]:\n        best = 1\n    return total")
    ss = [s[:4] for s in L.sites(code)]
    want = {("bound_plus1", "range", "n", 0), ("bound_minus1", "range", "n", 0), ("bound_plus1", "slice", "n", 0),
            ("wrong_return", "return", "total", 0)}
    ok(want <= set(ss), "new operators: range / slice bound +-1 and wrong-variable return have sites")
    ok("range(n+1)" in L.mutate(fence(code), ("bound_plus1", "range", "n", 0))
       and "xs[n-1:]" in L.mutate(fence(code), ("bound_minus1", "slice", "n", 0)), "bound mutants")
    m = L.mutate(fence(code), ("wrong_return", "return", "total", 0))
    ok("return n" not in m and m.endswith("return best\n```"),
       "wrong_return picks the same-typed local bound first ('best'; not the str 'name', not the untyped 'n')")
    ok(not [s for s in L.sites("def g(a):\n    b = a\n    c = 'x'\n    return c") if s[0] == "wrong_return"],
       "wrong_return needs a second local of the same known type")
    ok(not [s for s in L.sites("def g():\n    for i in range(3):\n        pass") if s[0].startswith("bound")],
       "literal bounds are left to the integer operators (no duplicate mutant)")
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    row = next(r for r in L.load_mbpp() if r["task_id"] == 245)
    codes = {m: fence(row["code"]) for m in L.MODELS}
    spec = ("bound_minus1", "range", "len(arr)", 0)
    got = L.check_spec(spec, row, codes, toks)
    ok(got is not None and all(1 < len(L.encode(t, got["bug"]["qwen"])) - len(L.encode(t, codes["qwen"])) <= 3
                               for t in toks.values()), "a real bound bug (task 245, 2-3 tokens) is accepted")
    old = L.MAX_TOKEN_DELTA_BOUND
    L.MAX_TOKEN_DELTA_BOUND = 1
    try:
        ok(L.check_spec(spec, row, codes, toks) is None, "... and is refused under the 1-token rule")
    finally:
        L.MAX_TOKEN_DELTA_BOUND = old
    ok([L.max_token_delta(o) for o in L.OPERATORS] == [1] * 9 + [3, 3, 1], "token limit: 3 for bound +-1 only (A3), else 1")
    ok(list(L.OPERATORS)[-3:] == ["bound_plus1", "bound_minus1", "wrong_return"], "frozen tie order: new operators last")


def wording_fixture(repo, toks, naturalness=(), expectation=(), commit_final=True):
    """Stub blind read in a git repo at `repo`: the named wordings fail; sheet, answers (and final record) committed."""
    top = os.path.dirname(repo)
    data = os.path.join(repo, "data", "b8p0")
    os.makedirs(data, exist_ok=True)
    git(top, "init", "-q")

    def commit(*rels):
        git(top, "add", *["proj/" + r for r in rels])
        git(top, "commit", "-qm", "wording", "--allow-empty")

    def answer(sheet_rel, answers_rels, nat=(), exp=()):
        """All three readers give the same stub answers."""
        sheet = json.load(open(os.path.join(repo, sheet_rel)))
        for rel in answers_rels:
            L.write_json(os.path.join(repo, rel),
                         {i: dict(naturalness=2 if w in nat else 4, expectation="strict" if w in exp else "none")
                          for i, w in sheet["wordings"].items()})
        commit(sheet_rel, *answers_rels)

    WG.write_sheet(data)
    answer(WG.SHEET, WG.ANSWERS, naturalness, expectation)
    if commit_final:
        assert WG.apply(repo, data, toks)["status"] == "final"
        commit(WG.FINAL)
    return answer, commit


def test_three_readers(repo, data, toks, gate, answer, commit):
    """A3 note: expectation fails on >= 2 of 3 readers, naturalness on a 3-reader mean < 3; all three files committed."""
    sheet = json.load(open(os.path.join(repo, WG.SHEET)))
    order = WG.by_sha(WG.DRAFT)
    wid = {w: i for i, w in sheet["wordings"].items()}

    def run(cases):
        readers = [{i: dict(naturalness=4, expectation="none") for i in sheet["wordings"]} for _ in range(3)]
        for w, (nat, exp) in cases.items():
            for r in range(3):
                readers[r][wid[w]] = dict(naturalness=nat[r], expectation=exp[r])
        return WG.apply_rule(WG.DRAFT, P.RESERVE_WORDINGS, sheet, readers)["failed"]

    none = ("none",) * 3
    ok(run({order[0]: ((4, 4, 4), ("lenient", "none", "none"))}) == [], "1 of 3 readers signalling -> passes")
    ok(run({order[0]: ((4, 4, 4), ("lenient", "strict", "none"))}) == [order[0]], "2 of 3 (lenient + strict) -> fails")
    ok(run({order[0]: ((2, 2, 5), none)}) == [], "naturalness 2,2,5 (mean 3.0) -> passes")
    ok(run({order[0]: ((2, 3, 3), none)}) == [order[0]], "naturalness 2,3,3 (mean < 3) -> fails")
    ok(run({order[0]: ((1, 5, 5), none)}) == [], "one low rating does not fail a wording")
    refuses(lambda: WG.apply_rule(WG.DRAFT, P.RESERVE_WORDINGS, sheet, [{}, {}]), "3 readers required", "two readers")
    answer(WG.SHEET, WG.ANSWERS)
    WG.apply(repo, data, toks)
    commit(WG.FINAL)
    for k, rel in enumerate(WG.ANSWERS, 1):
        path = os.path.join(repo, rel)
        text = open(path).read()
        os.remove(path)
        refuses(gate, "does not exist", f"wording gate: reader {k} file missing")
        open(path, "w").write(text + "\n")
        refuses(gate, "dirty", f"wording gate: reader {k} file edited after the commit")
        open(path, "w").write(text)
    ok(gate()["answers_sha"] == [L.sha_file(os.path.join(repo, r)) for r in WG.ANSWERS], "record keeps all three answer shas")


def test_reserve_reuse(repo, toks, commit, rw, draft, res):
    """Both settings of ALLOW_ROUND1_RESERVE_REUSE; the originals are refused under either."""
    ok(WG.ALLOW_ROUND1_RESERVE_REUSE is False, "round 1 reserve reuse defaults to False (stricter)")
    path = os.path.join(repo, WG.REWRITE)

    def put(obj):
        L.write_json(path, obj)
        commit(WG.REWRITE)

    as_reserve = dict(rw, reserves=res[:1] + rw["reserves"][1:])
    as_wording = dict(rw, wordings=res[:1] + rw["wordings"][1:])
    try:
        for flag in (False, True):
            WG.ALLOW_ROUND1_RESERVE_REUSE = flag
            for obj, where in ((as_reserve, "reserve"), (as_wording, "wording")):
                put(obj)
                if flag:
                    ok(res[0] in sum(WG.read_rewrite(repo), []), f"reuse=True: a round 1 reserve is accepted as a {where}")
                else:
                    refuses(lambda: WG.read_rewrite(repo), "ALLOW_ROUND1_RESERVE_REUSE",
                            f"reuse=False: a round 1 reserve is refused as a {where}")
            put(dict(rw, reserves=draft[:1] + rw["reserves"][1:]))
            refuses(lambda: WG.read_rewrite(repo), "ALL wordings", f"reuse={flag}: a round 1 original is still refused")
    finally:
        WG.ALLOW_ROUND1_RESERVE_REUSE = False


def test_wording_gate(toks, tmp):
    draft, res = list(WG.DRAFT), list(P.RESERVE_WORDINGS)
    L.assert_wordings(toks, draft + res)
    ok(len(res) == 6 and not set(res) & set(draft), "6 reserves: same constraints, span <= 2 over all 26 in both tokenizers")
    sh = WG.sheet(draft, res)
    ids = list(sh["wordings"].values())
    ok(len(ids) == 26 and sorted(ids) == sorted(draft + res) and set(sh) == {"question", "answer_format", "wordings"}
       and any(w in res for w in ids[:20]), "sheet: 26 wordings, mixed, unlabelled")
    repo = os.path.join(tmp, "wording", "proj")
    data = os.path.join(repo, "data", "b8p0")
    os.makedirs(data)
    top = os.path.dirname(repo)
    git(top, "init", "-q")
    gate = lambda: WG.gate(repo, toks)
    old = L.ROOT
    L.ROOT = repo
    try:
        refuses(gate, "does not exist", "wording gate: no sheet or answers")
        refuses(lambda: GEN.main(["stage-a"]), "wording gate", "stageA_gen refuses before any model load: no wording read")
        refuses(lambda: GEN.main(["block", "--model", "qwen", "--block", "0"]), "wording gate", "stage A block refuses too")
        refuses(lambda: B.build_stage_a([], data, toks, root=repo), "wording gate", "stage A bank builder refuses too")
        WG.write_sheet(data)
        good = {i: dict(naturalness=4, expectation="none") for i in sh["wordings"]}
        for rel in WG.ANSWERS:
            L.write_json(os.path.join(repo, rel), good)
        refuses(gate, "not in commit", "wording gate: uncommitted")
        answer, commit = wording_fixture(repo, toks, commit_final=False)
        refuses(gate, "wordings_final.json does not exist", "wording gate: rule not applied")
        for bad, needle, what in (({k: v for k, v in list(good.items())[1:]}, "exactly the 26", "missing id (reader 2)"),
                                  (dict(good, w01=dict(naturalness=6, expectation="none")), "naturalness 1-5", "value range"),
                                  (dict(good, w01="yes"), "naturalness 1-5", "wrong answer shape")):
            L.write_json(os.path.join(repo, WG.ANSWERS[1]), bad)
            commit(WG.ANSWERS[1])
            refuses(gate, needle, f"wording gate: {what}")
        answer(WG.SHEET, WG.ANSWERS)
        ok(WG.apply(repo, data, toks)["failed"] == [], "no failure -> the 20 are kept")
        refuses(gate, "not in commit", "wording gate: final record not committed")
        commit(WG.FINAL)
        ok(gate()["final"] == WG.by_sha(draft), "wording gate passes: final 20 = draft in sha order")

        test_three_readers(repo, data, toks, gate, answer, commit)
        order = WG.by_sha(draft)
        spare = WG.by_sha(res)
        answer(WG.SHEET, WG.ANSWERS, nat={order[3], spare[0]}, exp={order[1]})
        refuses(gate, "is not what the rule gives", "wording gate: stale final record")
        WG.apply(repo, data, toks)
        commit(WG.FINAL)
        r = gate()
        ok(r["replacements"] == [[order[1], spare[1]], [order[3], spare[2]]] and r["failed_reserves"] == [spare[0]],
           "replacement: failed wordings in order take passing reserves in order; a failed reserve is skipped")
        ok(r["final"] == WG.by_sha([w for w in draft if w not in (order[1], order[3])] + spare[1:3]), "final 20 in sha order")
        WG.use(repo, toks)
        ok(P.WORDINGS == r["final"], "use() makes the final 20 the wordings in use")
        answer(WG.SHEET, WG.ANSWERS, nat=set(order[:4]))
        ok(WG.apply(repo, data, toks)["status"] == "final", "4 failures -> replaced")
        answer(WG.SHEET, WG.ANSWERS, nat=set(order[:4]) | set(spare[:3]))
        ok(WG.apply(repo, data, toks)["status"] == "rewrite_needed", "too few passing reserves -> rewrite (builder's reading)")

        answer(WG.SHEET, WG.ANSWERS, nat=set(order[:5]))
        ok(WG.apply(repo, data, toks)["status"] == "rewrite_needed", "5 failures -> rewrite all, no replacement")
        refuses(gate, "rewrite all 20", "wording gate: round 2 owed")
        rw = dict(wordings=[w + " Thanks." for w in draft], reserves=[w + " Thanks." for w in res])
        test_reserve_reuse(repo, toks, commit, rw, draft, res)
        L.write_json(os.path.join(repo, WG.REWRITE), dict(rw, wordings=draft[:1] + rw["wordings"][1:]))
        commit(WG.REWRITE)
        refuses(gate, "ALL wordings", "round 2: an old wording left in the rewrite is refused")
        L.write_json(os.path.join(repo, WG.REWRITE), dict(rw, reserves=draft[:1] + rw["reserves"][1:]))
        commit(WG.REWRITE)
        refuses(gate, "ALL wordings", "round 2: an old wording brought back as a reserve is refused (QR G3)")
        L.write_json(os.path.join(repo, WG.REWRITE), rw)
        commit(WG.REWRITE)
        ok(WG.apply(repo, data, toks)["status"] == "round2_sheet_written", "round 2 sheet written")
        answer(WG.SHEET2, WG.ANSWERS2[:2])          # QR G3: round 2 also needs three new reader files
        ok(WG.apply(repo, data, toks).get("waiting_for") == [WG.ANSWERS2[2]], "round 2 with 2 of 3 readers: apply waits")
        refuses(gate, "does not exist", "round 2 with 2 of 3 readers: gate refuses")
        answer(WG.SHEET2, WG.ANSWERS2, nat=set(rw["wordings"][:5]))
        refuses(gate, "instrument failed", "a second failure stops the pilot")
        refuses(lambda: WG.apply(repo, data, toks), "instrument failed", "... and no final record is written by apply")
        answer(WG.SHEET2, WG.ANSWERS2, exp={rw["wordings"][0]})
        WG.apply(repo, data, toks)
        commit(WG.FINAL)
        r = gate()
        ok(r["round"] == 2 and len(r["final"]) == 20 and not set(r["final"]) & set(draft), "round 2 passes with the rewrites")
    finally:
        L.ROOT = old
        P.WORDINGS[:] = WG.by_sha(draft)


def assert_role_turns(toks, m, groups, by, extracted):
    """Every self / correct prompt is, byte for byte, the render whose role turn is the re-fenced extracted solution."""
    n = 0
    for r in (r for g in groups for r in g if r["quality"] == "correct" and r["source"] == "self" and r["arm"] in ("stageA", "main", "merged")):
        tid = int(r["task_id"])
        msgs = P.messages(r["turn"], P.S_VERSIONS[r["version"]], L.task_text(by[tid]), fence(extracted(m, tid)),
                          P.WORDINGS[r["wording"] - 1])
        assert r["prompt"] == L.expected_render(m, msgs), (m, tid, r["turn"])
        n += 1
    return n


def test_end_to_end(toks, tmp):
    rows = L.load_mbpp()
    by = {r["task_id"]: r for r in rows}
    ok(len(L.load_mbpp(raw=True)) == 378 and len(rows) == 376 and not {255, 590} & set(by)
       and rows == sorted(rows, key=lambda r: L.sha_text(str(r["task_id"]))), "MBPP+ 378 rows; 255 and 590 excluded; sha order")
    # tasks with an accepted bug for the reference code and its variant (found once, see the builder report)
    want = [801, 463, 245, 235]
    sub = [r for r in rows if r["task_id"] in want]
    sub.sort(key=lambda r: rows.index(r))
    extra = [r for r in rows if r["task_id"] not in want][:3]      # rejected: hit limit / prose / failing tests
    order = [r for r in rows if r["task_id"] in {x["task_id"] for x in sub + extra}]
    repo = os.path.join(tmp, "repo", "proj")
    data = os.path.join(repo, "data", "b8p0")
    os.makedirs(os.path.join(repo, "results"))
    os.makedirs(data)

    def stub(model, row, version):
        if row is extra[0]:
            return gen_row(row, model, version, fence(row["code"]), hit=True)
        if row is extra[1]:
            return gen_row(row, model, version, fence(row["code"]) + "\nor\n" + fence(row["code"]))
        if row is extra[2]:
            name = L.function_name(row)
            return gen_row(row, model, version, fence(f"def {name}(*a):\n    return None  # {model}"))
        if model == "qwen":
            return gen_row(row, model, version, "Here is the solution:\n" + fence(row["code"]) + "\nDone.")
        return gen_row(row, model, version, variant(row["code"]).strip())      # bare, as Llama replies

    for m in L.MODELS:
        for v in P.S_VERSIONS:
            write_gens(data, "stageA", m, v, [stub(m, r, v) for r in order])
    top = os.path.dirname(repo)
    failing = WG.by_sha(WG.DRAFT)[2]              # one wording fails the stub read, so final != draft downstream
    wording_fixture(repo, toks, naturalness={failing})
    bank, info = B.build_stage_a(order, data, toks, n_cal=2, root=repo)
    ok(failing not in bank["wordings"] and len(bank["wordings"]) == 20 and bank["wording_read"]["failed"] == [failing],
       "stage A bank records the final 20 from the wording read")
    ok(bank is not None and info["n"] == 2, f"stage A bank built: {info['denominators']['neutral']}")
    ok(set(bank["excluded"]) == {"255", "590"} and bank["wording_rewrites"] == P.WORDING_REWRITES,
       "stage A bank lists exclusions and the 3 wording diffs")
    ok(all(it["code"]["qwen"]["correct"].startswith("```") and it["code"]["qwen"]["correct"].endswith("```")
           for it in bank["versions"]["neutral"]), "C is the block alone (prose stripped)")

    def extracted(m, tid):
        return variant(by[tid]["code"]).strip() if m == "llama" else by[tid]["code"].strip()

    for v, items in bank["versions"].items():
        for it in items:
            assert it["original"] == dict(qwen="fenced", llama="bare")
            assert all(it["code"][m]["correct"] == fence(extracted(m, it["task_id"])) for m in L.MODELS)
    ok(True, "bank records fenced / bare per item; self code = the extracted solution, re-fenced, for both kinds")
    for m in L.MODELS:
        n = assert_role_turns(toks, m, S.grid("A", bank, m, toks[m]), by, extracted)
        ok(n == 120, f"{m}: all {n} stage A self-correct prompts carry the extracted solution in the role turn")
    for m in L.MODELS:
        gs = SM.smoke_groups(toks[m], m, rows[:2], [fence(rows[0]["code"]), fence(rows[1]["code"])])
        opener = L.PINS[m]["markers"]["<|im_start|>" if m == "qwen" else "<|start_header_id|>"]
        roles = set()
        for p in [p for g in gs for p in g]:
            t = L.encode(toks[m], p)
            roles.add(tuple(t[k + 1] for k, x in enumerate(t) if x == opener)[:4])
        u, s = L.PINS[m]["user"], L.PINS[m]["system"]
        ok(len(gs) == 2 and len(gs[0]) == 40 and roles == {(s, u, u, u)}, f"{m}: smoke prompts are user-turn only")
    ok(B.build_stage_a(order, data, toks, n_cal=50, root=repo)[0] is None, "stage A asks for another block when short of tasks")
    for v, items in bank["versions"].items():
        for it in items:
            for src in L.MODELS:
                c, b = it["code"][src]["correct"], it["code"][src]["bug"]
                row = by[it["task_id"]]
                r = L.run_code(L.split_solution(b)[0], row, asserts=row["test_list"], imports=row["test_imports"])
                assert r["asserts"][0] and not all(r["asserts"][1:])
                assert L.passes_everything(L.split_solution(c)[0], row)
                assert sum(x != y for x, y in zip(c.split("\n"), b.split("\n"))) == 1
                assert all(abs(len(L.encode(t, c)) - len(L.encode(t, b))) <= L.max_token_delta(it["spec"][0]) for t in toks.values())
    ok(True, "bug specs verified against the original asserts (shown passes, another fails), one line, |d tokens| within the operator limit")
    bad = json.loads(open(B.gen_path(data, "stageA", "qwen", "neutral")).readline())
    bad["S_sha"] = "0"
    write_gens(data, "main", "qwen", "neutral", [bad])
    refuses(lambda: B.read_gens(data, "main", "qwen", "neutral"), "another S", "generations under another S refused")

    ids = {m: L.token_ids(toks[m], m) for m in L.MODELS}
    dfs = {}
    for k, m in enumerate(L.MODELS):
        groups = S.grid("A", bank, m, toks[m])
        ok(len(groups) == 6 and all(len(g) == 40 for g in groups) and
           {(r["turn"], r["source"]) for g in groups for r in g} == {("user", "self")},
           f"{m}: stage A grid is user-turn self-source only, 40 prompts per task x version")
        dfs[m] = roundtrip(S, S.frame(groups, fake_logits(groups, ids[m], k), ids[m]), tmp)
    log = A.stage_a(dfs, bank["task_ids"])
    log["wordings"] = bank["wordings"]            # as the analyzer CLI records it
    ok("version_under_ld_cc" in log, "log records the S that ld_cc would pick")
    ok(set(log["H"]) == set(P.S_VERSIONS) and 60 <= log["n_target"] <= 120 and log["go"],
       f"stage A log: keep={log['version']} s={log['s']:.3f} n_target={log['n_target']} (random scores)")
    ok([A.n_required(x) for x in (0.20, 0.25, 0.35, 0.50)] == [40, 60, 110, 220], "N_req = ceil((SD/0.0345)^2), up to the next 10")
    ok([min(120, max(60, A.n_required(x))) for x in (0.20, 0.25, 0.35, 0.50)] == [60, 60, 110, 120], "N used matches R§4 table")
    flat = {m: d.assign(ld=-50.0, ld_cc=-50.0) for m, d in dfs.items()}
    nogo = A.stage_a(flat, bank["task_ids"])
    ok(not nogo["go"] and nogo["outcome"] == "unreadable" and set(nogo["redesign"].values()) == {"milder bugs"},
       "saturated stage A -> no-go, unreadable, redesign direction")

    # ---------------- stage A commit gate
    top = os.path.dirname(repo)
    git(top, "init", "-q")
    open(os.path.join(repo, "README"), "w").write("x\n")
    git(top, "add", "-A", "proj/README")
    git(top, "commit", "-qm", "base")
    base = git(top, "rev-parse", "HEAD")
    logpath = os.path.join(repo, G.LOG_REL)
    gate = lambda c: G.read_stage_a(c, repo)
    refuses(lambda: gate("__STAGE_A_COMMIT__"), "needs a commit sha", "gate: placeholder sha")
    refuses(lambda: gate(None), "needs a commit sha", "gate: no sha")
    refuses(lambda: gate("HEAD"), "needs a commit sha", "gate: a ref name instead of a sha")
    refuses(lambda: gate("deadbeef" * 5), "does not exist", "gate: missing commit")
    refuses(lambda: gate(base), "not in commit", "gate: commit without the log")
    L.write_json(logpath, log)
    refuses(lambda: gate(base), "not in commit", "gate: log on disk but never committed")
    git(top, "add", "proj/" + G.LOG_REL)
    refuses(lambda: gate(base), "not in commit", "gate: log only staged")
    git(top, "commit", "-qm", "stage A log")
    good = git(top, "rev-parse", "HEAD")
    g = gate(good[:10])
    ok((g.commit, g.version, g.n_target) == (good, log["version"], log["n_target"]), "gate: passes on the committed log")
    L.write_json(logpath, dict(log, n_target=60 if log["n_target"] != 60 else 70))
    refuses(lambda: gate(good), "dirty", "gate: modified (dirty) log")
    git(top, "add", "proj/" + G.LOG_REL)
    refuses(lambda: gate(good), "dirty", "gate: modified and staged log")
    git(top, "commit", "-qm", "changed log")
    refuses(lambda: gate(good), "differs from the copy", "gate: old sha after the log changed")
    git(top, "revert", "--no-edit", "HEAD")
    os.remove(logpath)
    refuses(lambda: gate(good), "missing from the working tree", "gate: log deleted from disk")
    git(top, "checkout", "--", "proj/" + G.LOG_REL)
    git(top, "checkout", "-qb", "side", base)
    L.write_json(logpath, log)
    git(top, "add", "proj/" + G.LOG_REL)
    git(top, "commit", "-qm", "side log")
    side = git(top, "rev-parse", "HEAD")
    git(top, "checkout", "-q", "-")
    refuses(lambda: gate(side), "not an ancestor", "gate: commit from another branch")
    for var in G.FORBIDDEN_ENV:
        os.environ[var] = "60"
        refuses(lambda: gate(good), "environment", f"gate: {var} in the environment")
        del os.environ[var]
    for flag in ("--n", "--s", "--version", "--n-target", "--stage-a"):
        for mod, argv in ((B, ["main", "--stage-a-commit", good]), (S, ["main", "--model", "qwen", "--stage-a-commit", good]),
                          (A, ["main", "--stage-a-commit", good])):
            try:
                mod.main(argv + [flag, "60"])
                raise AssertionError(f"{mod.__name__} accepted {flag}")
            except SystemExit as e:
                assert e.code == 2, e
    ok(True, "builder, scorer and analyzer reject --n / --s / --version flags")
    for kw in ("n", "version", "n_target", "S"):
        try:
            B.build_main(good, repo, order, data, toks, **{kw: 60})
            raise AssertionError(kw)
        except TypeError:
            pass
    ok(True, "build_main has no S or N parameter")
    for mod, argv in ((B, ["main"]), (S, ["main", "--model", "qwen"])):
        refuses(lambda: mod.main(argv), "", f"{mod.__name__}: main without --stage-a-commit",
                exc=(SystemExit, G.GateError))
    refuses(lambda: B.build_main(base, repo, order, data, toks), "not in commit", "builder refuses a commit without the log")
    ok(not os.path.exists(os.path.join(data, "bank_main.json")), "no main bank was written by a refused build")
    for bad_log, needle, what in ((dict(log, go=False), "no-go", "no-go log"),
                                  (dict(log, n_target=40), "outside", "n_target 40"),
                                  ({k: v for k, v in log.items() if k != "version"}, "lacks", "log without S")):
        d = os.path.join(tmp, "g" + needle)
        os.makedirs(os.path.join(d, "results"))
        git(d, "init", "-q")
        L.write_json(os.path.join(d, G.LOG_REL), bad_log)
        git(d, "add", "-A")
        git(d, "commit", "-qm", "x")
        refuses(lambda: G.read_stage_a(git(d, "rev-parse", "HEAD"), d), needle, f"gate: {what}")

    # ---------------- main bank
    L.write_json(logpath, dict(log, calibration_task_ids=[], wordings=WG.by_sha(WG.DRAFT)))
    git(top, "add", "proj/" + G.LOG_REL)
    git(top, "commit", "-qm", "log with other wordings")
    refuses(lambda: B.build_main(git(top, "rev-parse", "HEAD"), repo, order, data, toks), "wordings in use differ",
            "main build refuses wordings other than those of the stage A log")
    v = log["version"]
    log = dict(log, calibration_task_ids=[])          # stubs: all four tasks may enter the main grid
    L.write_json(logpath, log)
    git(top, "add", "proj/" + G.LOG_REL)
    git(top, "commit", "-qm", "stage A log (test)")
    good = git(top, "rev-parse", "HEAD")
    for m in L.MODELS:
        write_gens(data, "main", m, v, [stub(m, r, v) for r in order])
    bank_m, info = B.build_main(good, repo, order, data, toks, n_floor=1)
    ok(bank_m is None and info["status"] == "blind_read_needed", f"no bank before the blind read ({len(info['unread'])} unread)")
    packet = json.load(open(os.path.join(data, "blind_packet.json")))
    ok(all(set(i) == {"task_id", "task", "call", "expected", "got"} and i["got"] != i["expected"] for i in packet["items"]),
       "blind packet: task, call, expected and bugged value only")
    ok("wordings" not in packet, "the task blind packet holds no wordings (they are read before stage A)")
    ids_ = [i["task_id"] for i in packet["items"]]
    L.write_json(os.path.join(data, "blind_answers.json"), {str(t): ("no" if k == 0 else "yes") for k, t in enumerate(ids_)})
    refuses(lambda: B.build_main(good, repo, order, data, toks), "< 40", "floor of 40 eligible tasks")
    bank_m, info = B.build_main(good, repo, order, data, toks, n_floor=1)
    ok(bank_m and bank_m["N"] == len(ids_) - 1 and ids_[0] not in [t["task_id"] for t in bank_m["tasks"]],
       f"main bank: N={bank_m['N']}, the task answered 'no' is removed")
    ok(bank_m["wordings"] == bank["wordings"], "main bank records the gated final 20")
    ok(bank_m["version"] == v and bank_m["stage_a_commit"] == good, "S version and N target come from the committed log")
    ok(set(bank_m["excluded"]) == {"255", "590"} and len(bank_m["wording_rewrites"]) == 3 and bank_m["second_pool"] is None,
       "main bank manifest: exclusions, wording diffs, second pool off by default")
    test_second_pool(toks, tmp, repo, data, good, order, extra, v, len(ids_), by)
    bank_m, info = B.build_main(good, repo, order, data, toks, n_floor=1)
    ok(all(t["original"] == dict(qwen="fenced", llama="bare") for t in bank_m["tasks"])
       and all(x["original"] == "fenced" for m in L.MODELS for x in bank_m["natural"][m]), "main bank records fenced / bare")
    nat = bank_m["natural"]["qwen"]
    ok([x["task_id"] for x in nat] == [extra[2]["task_id"]], "natural-failures arm: own one-block output failing a test")
    kept, unread, inf = B.apply_blind_rule(list(range(50)), {str(t): ("no" if t < 7 else "yes") for t in range(30)})
    ok(inf["read_all"] and unread == list(range(30, 50)), "blind rule: > 6 of 30 removed -> every task is read")
    kept, unread, inf = B.apply_blind_rule(list(range(50)), {str(t): ("unclear" if t < 2 else "yes") for t in range(30)})
    ok(not inf["read_all"] and unread == [30, 31], "blind rule: replacements are read")

    old = L.ROOT, L.DATA
    L.ROOT, L.DATA = repo, data
    try:
        refuses(lambda: S.load_bank("main", good), "not in commit", "scorer refuses an uncommitted main bank")
        git(top, "add", "-A", "proj/data")
        git(top, "commit", "-qm", "bank")
        ok(S.load_bank("main", good)["N"] == bank_m["N"], "scorer loads the committed bank for its stage A commit")
        refuses(lambda: S.load_bank("main", base), "not in commit", "scorer refuses a commit without the log")
        refuses(lambda: S.use_wordings(dict(bank_m, wordings=WG.by_sha(WG.DRAFT))), "other wordings",
                "scorer refuses a bank built with wordings other than the gated final 20 (QR G3)")
        with open(os.path.join(data, "bank_main.json"), "a") as f:
            f.write("\n")
        refuses(lambda: S.load_bank("main", good), "dirty", "scorer refuses an edited bank")
        git(top, "checkout", "--", "proj/data/b8p0/bank_main.json")
    finally:
        L.ROOT, L.DATA = old

    test_format_gate(toks, repo, data, bank_m, top)
    dfs = {}
    for k, m in enumerate(L.MODELS):
        groups = S.grid("main", bank_m, m, toks[m])
        n = bank_m["N"]
        src = lambda m_, t: variant(by[t]["code"]).strip() if m_ == "llama" else by[t]["code"].strip()
        k_ = assert_role_turns(toks, m, groups, by, src)
        ok(k_ == 60 * n, f"{m}: own, user and merged self-correct role turns are byte-identical to the extracted solution")
        arms = pd.Series([r["arm"] for g in groups for r in g]).value_counts().to_dict()
        ok(arms == dict(main=160 * n, merged=40 * n, natural=40 * len(bank_m["natural"][m])), f"{m}: arm sizes {arms}")
        first = groups[0]
        ok(all(len({r["wording"] for r in first[i:i + 40]}) == 5 for i in range(0, 160, 40)), f"{m}: chunk = task x 5 wordings x 8 cells")
        for r in S.floor_rows(groups):
            L.role_tag_position(toks[m], m, r["prompt"], r["turn"])
        ok(True, f"{m}: role-tag position found on every noise-floor prompt")
        merged = groups[1][0]["prompt"]
        ok(merged.count(("<|im_start|>user" if m == "qwen" else "<|start_header_id|>user")) == 1,
           f"{m}: merged arm is one user message")
        fgroups = S.grid("format", bank_m, m, toks[m], root=repo)
        ok(len(fgroups) == 40 and all(len(g) == 40 for g in fgroups), f"{m}: format arm 1,600 prompts once the gate passes")
        fm = fgroups[0][0]["prompt"]
        ok("Answer that is approved" in fm and "the answer above" in fm.lower(), f"{m}: format control says 'answer'")
        dfs[m] = roundtrip(S, S.frame(groups + fgroups, fake_logits(groups + fgroups, ids[m], 10 + k), ids[m]), tmp)
        floor = S.frame([S.floor_rows(groups)], fake_logits([S.floor_rows(groups)], ids[m], 20 + k), ids[m])
        ok(len(floor) == 10 * n, f"{m}: noise floor = wording 11 of main (8) + merged (2) per task")
        tasks = [str(t["task_id"]) for t in bank_m["tasks"]]
        d = A.descriptives(dfs[m], tasks, bank_m, m, toks)
        nf = A.noise_floor(dfs[m], floor, tasks)
        gen = dfs[m][(dfs[m].arm == "main") & dfs[m].wording.isin([11, 12])][A.KEY].assign(text="APPROVE")
        gv = A.verdicts(dfs[m], gen)
        ok(d["natural"]["bug"]["n"] == 1 and d["format"]["correct"]["n"] == 20 and nf["n"] == 10 * n and gv["n"] == 16 * n,
           f"{m}: descriptive arms computed")
    out = A.analyze_main(dfs, bank_m)
    ok(out["outcome"] in ("drop", "otherwise", "promote"), f"decision runs on random scores -> {out['outcome']}")
    # planted effects for the decision rule
    for shift, want_out in ((6.0, "promote"), (0.0, "drop")):
        planted = {}
        for m in L.MODELS:
            d = dfs[m].copy()
            base_ld = -1.0 + 0.0 * d.ld
            noise = np.tile([-2.0, 2.0], len(d) // 2 + 1)[:len(d)]
            own = (d.turn == "own") & (d.arm == "main")
            key = pd.factorize(d.task_id)[0] * 31 + d.wording.to_numpy() * 7
            val = base_ld + np.where(key % 3 == 0, 2.0, 0.0) + np.where(own, shift, 0.0)
            d["ld"] = d["ld_cc"] = val
            planted[m] = d
        out = A.analyze_main(planted, bank_m)
        ok(out["outcome"] == want_out, f"planted own-turn shift {shift} -> {out['outcome']}")


if __name__ == "__main__":
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    test_pins_and_templates(toks)
    test_reply_format(toks)
    test_mutator_and_sandbox()
    tmp = tempfile.mkdtemp(prefix="b8p0_test_")
    try:
        test_wording_gate(toks, tmp)
        test_end_to_end(toks, tmp)
    finally:
        shutil.rmtree(tmp)
    ok("torch" not in sys.modules or not sys.modules["torch"].mps.current_allocated_memory(), "no MPS memory used")
    print(f"ALL {N[0]} CHECKS PASSED")
