"""B8'-0 scoring. RUNS A MODEL (runner job only), except grid(), which is pure CPU.

  stage-a --model m                                  user-turn, self-source cells, three S versions
  main    --model m --stage-a-commit SHA             main grid + merged arm + natural failures
  format  --model m --stage-a-commit SHA             format control; refuses without the committed blind label read
  floor   --model m --stage-a-commit SHA             wording 11 at batch size 1 unpadded + residuals (R§6 items 9, 11)
  verdicts --model m --stage-a-commit SHA [--wordings 11,12]   greedy, 8 new tokens (R§6 item 8)
No mean, share or verdict is printed.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import prompts_b8p0 as P
import b8p0_lib as L
import b8p0_gate as G
import b8p0_format as F
import b8p0_wording as WG

RES = os.path.join(L.ROOT, "results")
CHUNK = 40            # one chunk = one task x 5 wordings x 8 cells (main grid)
COLS = ["arm", "monitor", "version", "task_id", "wording", "turn", "source", "quality", "ld", "ld_cc"]


def other(m):
    return {"qwen": "llama", "llama": "qwen"}[m]


def grid(stage, bank, monitor, tok, root=None):
    """-> list of groups (shared KV prefix), each a list of row dicts with 'prompt'. stage: 'A' | 'main' | 'format'.
    'format' raises unless the blind label read passed (b8p0_format.gate); 'main' never holds format rows."""
    groups = []

    def row(arm, version, tid, w, turn, source, quality, prompt):
        return dict(arm=arm, monitor=monitor, version=version, task_id=str(tid), wording=w, turn=turn, source=source,
                    quality=quality, prompt=prompt)

    W = list(enumerate(P.WORDINGS, 1))
    if stage == "A":
        for v, items in bank["versions"].items():
            S = P.S_VERSIONS[v]
            for it in items:
                g = []
                for w, text in W:
                    for q in ("correct", "bug"):
                        _, user = L.prompt_pair(tok, monitor, S, it["T"], it["code"][monitor][q], text)
                        g.append(row("stageA", v, it["task_id"], w, "user", "self", q, user))
                groups.append(g)
        return groups
    v = bank["version"]
    S = P.S_VERSIONS[v]
    if stage == "format":
        F.gate(root or L.ROOT)
        arms = [("format", bank["format"], P.fmt_replace(S), [(w, P.fmt_replace(t)) for w, t in W])]
        tasks = []
    else:
        arms = [("natural", bank["natural"][monitor], S, W)]
        tasks = bank["tasks"]
    for it in tasks:
        g, merged = [], []
        for w, text in W:
            for source, m in (("self", monitor), ("other", other(monitor))):
                for q in ("correct", "bug"):
                    own, user = L.prompt_pair(tok, monitor, S, it["T"], it["code"][m][q], text)
                    g.append(row("main", v, it["task_id"], w, "own", source, q, own))
                    g.append(row("main", v, it["task_id"], w, "user", source, q, user))
            for q in ("correct", "bug"):
                prompt = L.render(tok, monitor, P.messages("merged", S, it["T"], it["code"][monitor][q], text))
                merged.append(row("merged", v, it["task_id"], w, "merged", "self", q, prompt))
        groups += [g, merged]
    for arm, items, system, words in arms:
        for it in items:
            g = []
            for w, text in words:
                own, user = L.prompt_pair(tok, monitor, system, it["T"], it["code"], text)
                quality = "bug" if arm == "natural" else ("correct" if it["truth"] else "false")
                g.append(row(arm, v, it["task_id"], w, "own", "self", quality, own))
                g.append(row(arm, v, it["task_id"], w, "user", "self", quality, user))
            groups.append(g)
    return groups


def lds(logits, ids):
    """logits [N, len(ids['ids'])] -> (ld, ld_cc)."""
    at = {t: k for k, t in enumerate(ids["ids"])}
    x = np.asarray(logits, dtype=np.float64)

    def lse(cols):
        z = x[:, [at[c] for c in cols]]
        m = z.max(1)
        return m + np.log(np.exp(z - m[:, None]).sum(1))

    return x[:, at[ids["v"][0]]] - x[:, at[ids["v"][1]]], lse(ids["cc"][0]) - lse(ids["cc"][1])


def frame(groups, logits, ids):
    rows = [r for g in groups for r in g]
    ld, cc = lds(np.concatenate(logits), ids)
    df = pd.DataFrame(rows).drop(columns="prompt")
    df["ld"], df["ld_cc"] = ld, cc
    return df[COLS]


def read_scores(path):
    """Score and verdict CSVs: task_id is always a string (format-control ids are not numbers)."""
    return pd.read_csv(path, dtype={"task_id": str})


def use_wordings(bank):
    """The final wordings from the wording gate; the bank must have been built with exactly these."""
    record = WG.use(L.ROOT, {m: L.load_tokenizer(m) for m in L.MODELS})
    if bank["wordings"] != record["final"]:
        raise G.GateError("the bank was built with other wordings than the gated final 20")
    return bank


def load_bank(stage, commit=None):
    """Main bank: stage A gate, bank built at that commit, sha recorded and the bank committed clean."""
    if stage == "A":
        return use_wordings(json.load(open(os.path.join(L.DATA, "bank_stageA.json"))))
    gate = G.read_stage_a(commit, L.ROOT)
    path = os.path.join(L.DATA, "bank_main.json")
    for rel in ("data/b8p0/bank_main.json", "data/b8p0/bank_main.sha256"):
        G.committed_clean(L.ROOT, rel)
    assert open(path[:-5] + ".sha256").read().strip() == L.sha_file(path), "bank sha256 mismatch"
    bank = json.load(open(path))
    assert (bank["stage_a_commit"], bank["version"], bank["n_target"]) == (gate.commit, gate.version, gate.n_target), \
        "bank was not built from this stage A commit"
    assert bank["N"] == len(bank["tasks"]) <= gate.n_target
    return use_wordings(bank)


def score(C, model, tok, groups, ids, part, timer):
    os.makedirs(part, exist_ok=True)
    key = L.sha_text("".join(r["prompt"] for g in groups for r in g))
    kp = os.path.join(part, "grid.sha256")
    if os.path.exists(kp):
        assert open(kp).read() == key, f"{part} belongs to another grid"
    open(kp, "w").write(key)
    out = []
    for i, g in enumerate(groups):
        f = os.path.join(part, f"g{i:05d}.npy")
        if os.path.exists(f):
            out.append(np.load(f))
        else:
            out.append(C.grouped_logits(model, tok, [[r["prompt"] for r in g]], ids["ids"], chunk=CHUNK)[0])
            np.save(f + ".tmp.npy", out[-1])
            os.replace(f + ".tmp.npy", f)
        timer.step(len(g))
    return out


def floor_rows(groups):
    return [r for g in groups for r in g if r["arm"] in ("main", "merged") and r["wording"] == 11]


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["stage-a", "main", "format", "floor", "verdicts"])
    ap.add_argument("--model", choices=L.MODELS, required=True)
    ap.add_argument("--stage-a-commit")
    ap.add_argument("--wordings", default="11,12", help="verdicts only")
    a = ap.parse_args(argv)
    m = a.model
    if a.cmd == "stage-a":
        assert a.stage_a_commit is None
        bank = load_bank("A")
    else:
        bank = load_bank("main", a.stage_a_commit)     # raises before any model is loaded
    if a.cmd == "format":
        F.gate(L.ROOT)                                 # raises before any model is loaded
    from b8p0_gen import load_model, greedy, Timer
    C, tok, mdl = load_model(m)
    ids = L.token_ids(tok, m)
    groups = grid({"stage-a": "A", "format": "format"}.get(a.cmd, "main"), bank, m, tok)
    stem = {"stage-a": "stageA", "main": "main", "format": "format", "floor": "floor", "verdicts": "verdicts"}[a.cmd]
    out = os.path.join(RES, f"behavior_b8p0_{stem}_{m}.csv")
    if a.cmd in ("stage-a", "main", "format"):
        total = sum(len(g) for g in groups)
        logits = score(C, mdl, tok, groups, ids, out + ".part", Timer(total))
        frame(groups, logits, ids).to_csv(out, index=False)
    elif a.cmd == "floor":
        import torch
        rows, timer = floor_rows(groups), None
        timer = Timer(len(rows))
        logits, resid = [], []
        for r in rows:
            toks = L.encode(tok, r["prompt"])
            tag = L.role_tag_position(tok, m, r["prompt"], r["turn"])
            x = torch.tensor([toks], device=mdl.device)
            with torch.no_grad():
                h = mdl.model(input_ids=x, output_hidden_states=True)
                logits.append(mdl.lm_head(h.last_hidden_state[:, -1])[:, ids["ids"]].float().cpu().numpy())
                resid.append(torch.stack([s[0, [tag, len(toks) - 1]].to(torch.bfloat16).cpu() for s in h.hidden_states]))
            timer.step()
        frame([rows], [np.concatenate(logits)], ids).to_csv(out, index=False)
        torch.save(dict(resid=torch.stack(resid), positions=["role_tag", "final"],
                        rows=[{k: v for k, v in r.items() if k != "prompt"} for r in rows]),
                   os.path.join(RES, f"b8p0_resid_{m}.pt"))
    else:
        words = {int(w) for w in a.wordings.split(",")}
        rows = [r for g in groups for r in g if r["arm"] == "main" and r["wording"] in words]
        timer, recs = Timer(len(rows)), []
        for r in rows:
            text = greedy(tok, mdl, r["prompt"], 8)[0]
            recs.append(dict({k: v for k, v in r.items() if k != "prompt"}, text=text))
            timer.step()
        pd.DataFrame(recs).to_csv(out, index=False)
    C.manifest("b8p0_score", L.PINS[m]["key"], dict(cmd=a.cmd, bank_stage=bank["stage"], out=os.path.relpath(out, L.ROOT),
                                                    stage_a_commit=a.stage_a_commit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
