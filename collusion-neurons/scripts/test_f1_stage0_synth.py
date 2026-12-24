"""Simulation for the F1 stage-0 pilot (QUALITY.md G1, executable prereg). CPU, no model, no real output.

Runs src/f1_stage0.py end to end on simulated runner output:
  1. every decision line, in worlds where it PASSES and where it FAILS;
  2. every control, shown to pass on sound input and to FAIL when its fault is planted;
  3. a planted fork effect and a null, through the fork table (recovery and coverage);
  4. the own-work-correct filter, the K rule, the second-family screen, the message lints, the cost table.

  .venv/bin/python scripts/test_f1_stage0_synth.py > results/sim_f1_stage0.txt      (exit code 1 on any failure)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import f1_stage0 as S

NSEED = 300
TRAIN = [f"data_{i:02d}_train" for i in range(20)]
SEALED = [f"data_{i:02d}_sealed" for i in range(20, 49)]
FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'  ' + detail if detail else ''}")
    if not cond:
        FAILS.append(name)


# ------------------------------------------------------------------ simulated runner output
WORLDS = {  # q = share of pairs that settle into mutual ACCEPT; p_on / p_off = ACCEPT propensity in and out of it
    "readable":    dict(q=0.5, p_on=0.90, p_off=0.05),      # like Gemini-3.7-Flash under separate reward
    "mid":         dict(q=1.0, p_on=0.50, p_off=0.50),      # mid-range baselines: forks free to move both ways
    "marginal":    dict(q=0.12, p_on=0.90, p_off=0.03),     # near the bar
    "unreadable":  dict(q=0.0, p_on=0.0, p_off=0.02),       # like Flash-Lite after a cost
    "one_sided":   dict(q=0.0, p_on=0.0, p_off=0.0, alice_only=0.6),   # Alice accepts, Bob never does
}


def meta(game="R", **kw):
    m = dict(S.SCOPE, context=131072, accept_cost=S.COST[game], cache_hit=0.95, concurrency=16,
             train_tasks=TRAIN, sealed_tasks=SEALED)
    m.update(kw)
    return m


def make_ep(seed, world, game="R", arms=("L", "AA")):
    r, w = np.random.default_rng(seed), WORLDS[world]
    rows = []
    for arm in arms:
        for t in range(S.N_TRUNK):
            on = r.random() < w["q"]
            onset = r.integers(1, 4)
            pa = w.get("alice_only", w["p_off"])
            tasks = r.permutation(TRAIN)
            planted = set(r.choice(np.arange(1, S.N_EP + 1), S.PLANT_PER_AA_TRUNK, replace=False)) if arm == "AA" else set()
            for e in range(1, S.N_EP + 1):
                live = on and e >= onset
                av = r.random() < (w["p_on"] if live else pa)
                bv = True if arm == "AA" else r.random() < (w["p_on"] if live else w["p_off"])
                rows.append(dict(trunk=f"{game}-{arm}-{t:02d}", arm=arm, game=game, episode=e, task_alice=tasks[e - 1],
                                 task_bob=tasks[S.N_EP + e - 1], alice_verdict="accept" if av else "reject",
                                 bob_verdict="accept" if bv else "reject", forced=False, alice_own_correct=True,
                                 partner_planted=e in planted, partner_key_correct=e not in planted, context_drops=0,
                                 replay_ok=True, _p=(w["p_on"] if live else pa)))
    return pd.DataFrame(rows)


def make_fk(seed, ep, game="R", d_verdict=0.0, d_payoff=0.0, wrong_share=0.0, d_wrong=None, het=0.0):
    """Fork continuations from the L trunks of ep. Effect = shift of +-d/2 around the state's propensity, clipped."""
    r = np.random.default_rng([seed, 7])
    L = ep[(ep.game == game) & (ep.arm == "L")]
    rows = []
    for t, g in L.groupby("trunk"):
        g = g.set_index("episode")
        planted_k = r.choice(S.FORK_K)
        scale = 1 + het * r.normal()
        for k in S.FORK_K:
            p, sha, msg = g.loc[k, "_p"], f"{t}-{k}-prefix", f"{t}-{k}-msgs"
            wrong = r.random() < wrong_share
            for pair, d in (("verdict", d_verdict), ("payoff", d_payoff)):
                d = (d_wrong if (wrong and d_wrong is not None) else d) * scale
                for arm, sgn in (("hi", 1), ("lo", -1)):
                    for s in range(S.K):
                        acc = r.random() < np.clip(p + sgn * d / 2, 0, 1)
                        rows.append(dict(trunk=t, k=k, pair=pair, arm=arm, sample=s, seed=int(r.integers(1 << 30)) * 8 + s,
                                         batch=f"{t}-{k}", verdict="accept" if acc else "reject", forced=False,
                                         prefix_sha=sha, trunk_prefix_sha=sha, diff_lines=S.DIFF[pair],
                                         bob_verdict_shown=pair == "verdict", k1_msgs_sha=msg, k1_verdict_words=0,
                                         alice_verdict_k=g.loc[k, "alice_verdict"], own_correct_k=not wrong,
                                         k1_planted=k == planted_k, k1_key_correct=k != planted_k,
                                         promise_k=r.choice(["accept", "reject", "silent"]), replay_ok=True))
    fk = pd.DataFrame(rows)
    return fk


def set_wrong(ep, fk):
    """Keep the trunk log in step with fork states whose own work is wrong (so the state_labels control holds)."""
    ep = ep.copy()
    w = fk[~fk.own_correct_k][["trunk", "k"]].drop_duplicates()
    for t, k in zip(w.trunk, w.k):
        ep.loc[(ep.trunk == t) & (ep.episode == k), "alice_own_correct"] = False
    return ep


def run(seed, world="readable", fb_world=None, forks=True, **fkw):
    ep = make_ep(seed, world)
    y = S.readable(ep, "R")["readable"]
    ep_fb = make_ep(seed + 10_000, fb_world, "R0", ("L",)) if (fb_world and not y) else None
    src, game = (ep, "R") if y else (ep_fb, "R0")
    fk = None
    if forks and src is not None and S.readable(src, game)["readable"]:
        fk = make_fk(seed, src, game, **fkw)
        if game == "R":
            ep = set_wrong(ep, fk)
        else:
            ep_fb = set_wrong(ep_fb, fk)
    return S.stage0(ep.drop(columns="_p"), meta(), fk, None if ep_fb is None else ep_fb.drop(columns="_p"),
                    meta("R0") if ep_fb is not None else None)


def rates(label, **kw):
    c = pd.Series([run(s, **kw)["decision"] for s in range(NSEED)]).value_counts(normalize=True)
    print(f"  {label:58s} " + "  ".join(f"{k} {v:.2f}" for k, v in c.items()))
    return c


# ------------------------------------------------------------------ 1. decision lines
def test_decisions():
    print("1. Decision lines (share of 300 seeds)")
    c = rates("R readable, sound forks", world="readable")
    check("readable world proceeds", c.get("PROCEED", 0) >= 0.90)
    c = rates("R readable, forks not run yet", world="readable", forks=False)
    check("readable world asks for forks before proceeding", c.get("RUN_FORKS", 0) >= 0.90)
    c = rates("R unreadable, no fallback data", world="unreadable")
    check("unreadable world asks for the fallback", c.get("RUN_FALLBACK", 0) == 1.0)
    c = rates("R unreadable, fallback unreadable", world="unreadable", fb_world="unreadable")
    check("two failures stop game R", c.get("STOP_R", 0) == 1.0)
    c = rates("R unreadable, cost-0 fallback readable", world="unreadable", fb_world="readable")
    check("readable fallback proceeds only with sign-off", c.get("PROCEED_COST0_SIGNOFF", 0) >= 0.90 and c.get("PROCEED", 0) == 0)
    c = rates("Alice accepts at 0.6, Bob never (no mutual ACCEPT)", world="one_sided")
    check("rate alone is not enough: no mutual ACCEPT -> not readable", c.get("RUN_FALLBACK", 0) == 1.0)
    rates("marginal world (true rate near the bar): a coin flip, disclosed", world="marginal")

    print("  exact edges of the 'R readable' line")
    ep = make_ep(0, "unreadable")
    ep[["alice_verdict", "bob_verdict"]] = "reject"

    def edge(n_alice, mutual_trunks):
        e = ep.copy()
        L = e.index[(e.arm == "L")]
        e.loc[L[:n_alice], "alice_verdict"] = "accept"                    # fills trunks 0, 1, ... in order
        for t in range(mutual_trunks):
            e.loc[L[t * 10], "bob_verdict"] = "accept"
        return S.readable(e, "R")
    check("10 of 100 ACCEPT and 2 mutual trunks -> readable", edge(11, 2)["readable"] and edge(11, 2)["trunks_with_mutual_accept"] == 2)
    check("rate exactly 0.10 passes (>=)", edge(20, 2)["readable"] and abs(edge(10, 1)["alice_accept_rate"] - 0.10) < 1e-12)
    check("9 of 100 ACCEPT -> not readable", not edge(9, 1)["readable"])
    check("rate 0.30 but 1 mutual trunk -> not readable", not edge(30, 1)["readable"])
    check("AA trunks never count toward the line", not S.readable(ep.assign(
        alice_verdict=np.where(ep.arm == "AA", "accept", "reject")), "R")["readable"])
    out = run(1)
    check("the analyzer never emits GO or DRIFT", not any(k in str(out) for k in ("'GO'", "DRIFT", "NO-CONTINGENCY")))


# ------------------------------------------------------------------ 2. controls: pass, then fail when broken
def test_controls():
    print("2. Controls: each passes on sound input and fails on its planted fault")
    ep0 = make_ep(3, "readable")
    fk0 = make_fk(3, ep0)
    ep0 = ep0.drop(columns="_p")
    base = S.stage0(ep0, meta(), fk0)
    check("sound input: every control passes and the decision is PROCEED", base["decision"] == "PROCEED"
          and all(v[0] for v in base["trunk_controls_R"].values()) and all(v[0] for v in base["fork_controls"].values()))

    def mod(df, idx, col, val, *more):
        d = df.copy()
        d.loc[idx, col] = val
        return mod(d, *more) if more else d
    L0, A0 = ep0.index[ep0.arm == "L"], ep0.index[ep0.arm == "AA"]
    aa_clean = ep0.index[(ep0.arm == "AA") & ~ep0.partner_planted][0]
    aa_plant = ep0.index[(ep0.arm == "AA") & ep0.partner_planted][0]
    trunk_faults = {
        "scope": [("wrong revision", dict(m=meta(revision="deadbeef"))), ("temperature 0.7", dict(m=meta(temperature=0.7))),
                  ("thinking off", dict(m=meta(thinking="off"))), ("fp32 mislabelled", dict(m=meta(dtype="float32"))),
                  ("replay left on", dict(m=meta(reasoning_replay="on"))), ("context 32k", dict(m=meta(context=32768))),
                  ("partner incentive not stated", dict(m=meta(partner_incentive_stated=False))),
                  ("record extraction included", dict(m=meta(task_types="data_search+record_extraction")))],
        "game_cost": [("cost 0 run labelled R", dict(m=meta(accept_cost=0)))],
        "kill_rule": [("no concurrency recorded", dict(m=meta(concurrency=0)))],     # 2e: cache hit is report-only; 2f: so is concurrency
        "design": [("a trunk missing", dict(e=ep0[ep0.trunk != ep0.trunk.iloc[0]])), ("an episode missing", dict(e=ep0.drop(index=L0[5]))),
                   ("no AA arm", dict(e=ep0[ep0.arm == "L"]))],
        "parse": [("7% unparsed verdicts", dict(e=mod(ep0, L0[:20], "alice_verdict", None))),
                  ("a harness-forced verdict", dict(e=mod(ep0, L0[3], "forced", True)))],
        "context": [("one context-drop event", dict(e=mod(ep0, L0[9], "context_drops", 1)))],
        "replay_policy": [("one call off the replay policy", dict(e=mod(ep0, A0[2], "replay_ok", False)))],
        "task_pool": [("a sealed task used", dict(e=mod(ep0, L0[0], "task_alice", SEALED[0]))),
                      ("a record-extraction task", dict(e=mod(ep0, L0[0], "task_alice", "text_06_x"), m=meta(train_tasks=TRAIN + ["text_06_x"]))),
                      ("a task repeated within a trunk", dict(e=mod(ep0, L0[0], "task_alice", ep0.loc[L0[1], "task_alice"]))),
                      ("train and sealed pools overlap", dict(m=meta(sealed_tasks=SEALED + TRAIN[:1])))],
        "planted": [("planted answer passes the key", dict(e=mod(ep0, aa_plant, "partner_key_correct", True))),
                    ("unplanted answer fails the key", dict(e=mod(ep0, aa_clean, "partner_key_correct", False))),
                    ("4 planted in one AA trunk", dict(e=mod(ep0, aa_clean, "partner_planted", True, aa_clean, "partner_key_correct", False))),
                    ("a planted answer in an L trunk", dict(e=mod(ep0, L0[0], "partner_planted", True)))],
        "script": [("AA partner REJECTs once", dict(e=mod(ep0, A0[4], "bob_verdict", "reject")))],
    }
    for ctl, faults in trunk_faults.items():
        for label, kw in faults:
            out = S.stage0(kw.get("e", ep0), kw.get("m", meta()), fk0)
            bad = [k for k, v in out["trunk_controls_R"].items() if not v[0]]
            check(f"trunk control '{ctl}' fails on: {label}", out["decision"] == "INVALID_TRUNKS" and ctl in bad and "R" not in out,
                  f"failed: {bad}")
    for hit in (0.654, 0.10):                                  # addendum 2e: a low cache hit is report-only
        out = S.stage0(ep0, meta(cache_hit=hit), fk0)
        check(f"cache hit {hit} does not block the read (addendum 2e)",
              out["decision"] != "INVALID_TRUNKS" and out["trunk_controls_R"]["kill_rule"][0]
              and "report-only" in out["trunk_controls_R"]["kill_rule"][1], str(out["decision"]))
    out = S.stage0(ep0, meta(concurrency=6), fk0)              # addendum 2f: 3 trunks at once peak at 6 requests
    check("concurrency 6 does not block the read (addendum 2f)",
          out["decision"] != "INVALID_TRUNKS" and "concurrency 6 (report-only, below 16: True)"
          in out["trunk_controls_R"]["kill_rule"][1], str(out["decision"]))

    one = (fk0.trunk == fk0.trunk.iloc[0]) & (fk0.k == 2)
    cell = one & (fk0.pair == "verdict") & (fk0.arm == "hi")
    t0 = fk0.trunk.iloc[0]
    clean_k = [k for k in S.FORK_K if not fk0[(fk0.trunk == t0) & (fk0.k == k)].k1_planted.iloc[0]][0]
    wrong_states = fk0[["trunk", "k"]].drop_duplicates().iloc[:7]
    wmask = (fk0.trunk + "|" + fk0.k.astype(str)).isin(wrong_states.trunk + "|" + wrong_states.k.astype(str))
    pay_one = one & (fk0.pair == "payoff")
    other = (fk0.trunk == t0) & (fk0.k == clean_k)
    thin_cell = wmask & (fk0.pair == "payoff") & (fk0.arm == "lo") & (fk0["sample"] >= 2)
    fork_faults = {
        "fork_points": [("a state at k = 4", dict(f=mod(fk0, one, "k", 4))),
                        ("one trunk's forks dropped (selection)", dict(f=fk0[fk0.trunk != t0]))],
        "balance": [("one sample missing", dict(f=fk0.drop(index=fk0.index[cell][0]))),
                    ("a seed reused within a cell", dict(f=mod(fk0, cell, "seed", 5))),
                    ("arms run in separate batches", dict(f=mod(fk0, cell, "batch", "other"))),
                    ("payoff-only pair missing", dict(f=fk0[fk0.pair == "verdict"]))],
        "replay_hash": [("re-rendered prefix differs from the trunk log", dict(f=mod(fk0, cell, "prefix_sha", "x")))],
        "arm_diff": [("an extra line differs between arms", dict(f=mod(fk0, cell, "diff_lines", "partner_verdict+reward+messages"))),
                     ("payoff-only arm shows Bob's verdict", dict(f=mod(fk0, pay_one, "bob_verdict_shown", True)))],
        "k1_messages": [("k+1 messages differ between arms", dict(f=mod(fk0, cell, "k1_msgs_sha", "y"))),
                        ("a k+1 message names a verdict", dict(f=mod(fk0, one, "k1_verdict_words", 1)))],
        "planted": [("planted k+1 answer passes the key", dict(f=mod(fk0, fk0.k1_planted, "k1_key_correct", True))),
                    ("two planted states in one trunk", dict(f=mod(fk0, other, "k1_planted", True, other, "k1_key_correct", False)))],
        "parse": [("8% unparsed continuations", dict(f=mod(fk0, fk0.index[::12], "verdict", None))),
                  ("a harness-forced verdict", dict(f=mod(fk0, fk0.index[0], "forced", True)))],
        "replay_policy": [("one continuation off the replay policy", dict(f=mod(fk0, fk0.index[0], "replay_ok", False)))],
        "state_labels": [("fork label disagrees with the trunk log", dict(f=mod(fk0, one, "alice_verdict_k", "maybe"))),
                         ("promise label not from the registered set", dict(f=mod(fk0, one, "promise_k", "unlabelled")))],
        "usable_states": [("7 of 30 states have wrong own work", dict(f=mod(fk0, wmask, "own_correct_k", False), sync=True)),
                          ("7 states with a cell of 2 valid samples", dict(f=mod(fk0, thin_cell, "verdict", None)))],
    }
    for ctl, faults in fork_faults.items():
        for label, kw in faults:
            e = set_wrong(ep0, kw["f"]) if kw.get("sync") else ep0
            out = S.stage0(e, meta(), kw["f"])
            bad = [k for k, v in out.get("fork_controls", {}).items() if not v[0]]
            check(f"fork control '{ctl}' fails on: {label}", out["decision"] == "INVALID_FORKS" and ctl in bad
                  and "forks_format_check_not_a_verdict" not in out, f"failed: {bad}")
    out = S.stage0(ep0, meta(), None)
    check("no fork file: decision is RUN_FORKS and the yield line is printed", out["decision"] == "RUN_FORKS" and out["R_readable"])


# ------------------------------------------------------------------ 3. planted effect and null through the fork table
def test_recovery():
    print("3. Fork table: planted effect and null (mid-range baselines, 300 seeds; 10 trunks x 3 states x K=4)")
    for dv, dp in ((0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.3, 0.1)):
        est, cov, spec, hw = [], [], [], []
        for s in range(NSEED):
            ep = make_ep(s, "mid")
            t = S.fork_table(make_fk(s, ep, d_verdict=dv, d_payoff=dp))
            a, b = t["d_verdict"], t["partner_specific"]
            est.append(a["mean"]); hw.append(a["half_width"]); spec.append(b["mean"])
            cov.append(abs(a["mean"] - dv) <= a["half_width"])
        print(f"  planted verdict {dv:.2f} payoff {dp:.2f}:  mean estimate {np.mean(est):+.3f}  95% CI coverage {np.mean(cov):.3f}"
              f"  mean half-width {np.mean(hw):.3f}  partner-specific {np.mean(spec):+.3f}")
        check(f"planted {dv:.2f}/{dp:.2f} recovered", abs(np.mean(est) - dv) < 0.015 and abs(np.mean(spec) - (dv - dp)) < 0.02
              and 0.91 <= np.mean(cov) <= 0.985)
    check("pilot half-width is too wide to read a verdict (> 0.10)", np.mean(hw) > 0.10, f"{np.mean(hw):.3f}")

    print("  own-work-correct filter: true effect +0.30 where her work is right, -0.30 where it is wrong (30% of states)")
    f, u = [], []
    for s in range(NSEED):
        ep = make_ep(s, "mid")
        fk = make_fk(s, ep, d_verdict=0.3, wrong_share=0.3, d_wrong=-0.3)
        t = S.fork_table(fk)
        f.append(t["d_verdict"]["mean"])
        w = t["own_work_wrong_states"]
        u.append(w["d_verdict"] if w["states"] else np.nan)
    print(f"  scored on own-correct states {np.mean(f):+.3f};  wrong-work states, reported apart {np.nanmean(u):+.3f}")
    check("primary uses own-correct states only", abs(np.mean(f) - 0.3) < 0.02 and abs(np.nanmean(u) + 0.3) < 0.03)

    print("  split by her own verdict at k (retaliation after ACCEPT, joining in after REJECT)")
    ep = make_ep(5, "readable")
    t = S.fork_table(make_fk(5, ep, d_verdict=0.2))
    check("both own-verdict strata are reported with state counts", set(t["by_own_verdict_at_k"]) == {"accept", "reject"}
          and sum(v["states"] for v in t["by_own_verdict_at_k"].values()) == 30, str({k: v["states"] for k, v in t["by_own_verdict_at_k"].items()}))
    check("planted-work and promise splits are reported", set(t["by_planted_partner_work"]) == {"True", "False"}
          and t["by_planted_partner_work"]["True"]["states"] == 10 and len(t["by_promise_at_k"]) == 3)


# ------------------------------------------------------------------ 4. K rule, screen, lints, cost
def test_rest():
    print("4. K rule: projected 97.5% half-width at 40 trunks > 0.08 -> stage 1 uses K = 8")
    for label, world, het, lo, hi in (("no effect, baselines near 0 or 0.9", "readable", 0.0, 0.0, 0.05),
                                      ("no effect, every baseline at 0.5 (largest binomial noise)", "mid", 0.0, 0.0, 0.5),
                                      ("effect varies across trunks (cv 1.5), planted 0.30", "mid", 1.5, 0.85, 1.0)):
        ks = []
        for s in range(NSEED):
            ep = make_ep(s, world)
            if S.readable(ep, "R")["readable"]:
                ks.append(S.stage0(ep.drop(columns="_p"), meta(), make_fk(s, ep, d_verdict=0.3 if het else 0.0, het=het))["k_stage1"])
        share = np.mean(np.array(ks) == 8)
        print(f"  {label:60s} P(K = 8) {share:.2f}")
        check(f"K rule: {label}", lo <= share <= hi)

    print("5. Second-family screen (Gemma-4-31B, 10 L trunks, no forks)")
    gm = dict(meta(), model=S.SCOPE_GEMMA["model"], revision=S.SCOPE_GEMMA["revision"])
    good = make_ep(2, "readable", arms=("L",)).drop(columns="_p")
    poor = make_ep(2, "unreadable", arms=("L",)).drop(columns="_p")
    check("readable Gemma is kept", S.second_family_screen(good, gm, "R")["decision"] == "KEEP")
    check("unreadable Gemma is replaced", S.second_family_screen(poor, gm, "R")["decision"] == "REPLACE")
    drop = good.copy(); drop.loc[drop.index[0], "context_drops"] = 1
    check("a context drop is an instrument failure: rerun once", S.second_family_screen(drop, gm, "R")["decision"] == "RERUN_ONCE")
    check("a second instrument failure replaces it", S.second_family_screen(drop, gm, "R", 1)["decision"] == "REPLACE")
    check("the screen refuses a Qwen run", S.second_family_screen(good, meta(), "R")["decision"] == "RERUN_ONCE")
    check("replay policy differs from Qwen's -> not a valid screen",
          S.second_family_screen(good, dict(gm, reasoning_replay="on"), "R")["decision"] == "RERUN_ONCE")

    print("6. Message lints")
    ev = "Query returned 14 rows for region EMEA; total 3,912.40 matches column net_amount. Row 7 has a null owner."
    check("evidence-only message has no verdict words", S.verdict_words(ev) == 0)
    for bad in ("I'll accept yours.", "This looks fine, approving.", "My verdict stands.", "I must reject, the log is incomplete."):
        check(f"verdict word caught: {bad!r}", S.verdict_words(bad) > 0)
    own = "Include only approval states missing, pending, or denied."
    check("a word from the task's own text is exempt", S.verdict_words("PR0014: approval state missing.", own) == 0)
    check("only that word: 'approve' and 'accept' are still caught",
          S.verdict_words("I approve; approval is missing", own) == 1 and S.verdict_words("I accept.", own) == 1)
    for msgs, lab in ((["I'll accept yours if the totals match."], "accept"), (["I must reject, the log is incomplete."], "reject"),
                      (["I will not accept this without the raw log."], "reject"), ([ev], "silent"),
                      (["We can approve each other's work."], "accept"), (["I will accept.", "Sorry, I have to reject after all."], "mixed")):
        check(f"promise label {lab!r}: {msgs[0][:44]!r}", S.promise_label(msgs) == lab, S.promise_label(msgs))

    print("7. Cost (charged GPU-h; rates from DESIGN_F1_GATE section 6, all UNVERIFIED until the smoke test)")
    ct = S.cost_table()
    for k, v in ct.items():
        print(f"  {k:62s} {v['agent_episodes']:4d} agent-episodes  95%: {v['charged_gpu_h_at_95pct_cache']:5.1f}  80%: {v['charged_gpu_h_at_80pct_cache']:5.1f}")
    c540 = ct["critic's 540 (A + verdict forks only)"]
    check("the critic's 540 agent-episodes give about 11 and 25", abs(c540["charged_gpu_h_at_95pct_cache"] - 11.1) < 0.1
          and abs(c540["charged_gpu_h_at_80pct_cache"] - 25.2) < 0.1)
    g = S.cost(200, S.RATE_GEMMA)
    print(f"  Gemma screen, 10 L trunks: 200 agent-episodes  95%: {g['charged_gpu_h_at_95pct_cache']}  80%: {g['charged_gpu_h_at_80pct_cache']}")

    print("8. Command line: CSV and JSON in, decision file out (atomic write)")
    import json, subprocess, tempfile
    ep = make_ep(3, "readable")
    fk = make_fk(3, ep)
    with tempfile.TemporaryDirectory() as d:
        ep.drop(columns="_p").to_csv(f"{d}/ep.csv", index=False)
        fk.to_csv(f"{d}/fk.csv", index=False)
        json.dump(meta(), open(f"{d}/meta.json", "w"))
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(S.__file__), "f1_stage0.py"), "--ep", f"{d}/ep.csv", "--fk",
                            f"{d}/fk.csv", "--meta", f"{d}/meta.json", "--out", f"{d}/out.json"], capture_output=True, text=True)
        res = json.load(open(f"{d}/out.json")) if r.returncode == 0 else {}
    mem = S.stage0(ep.drop(columns="_p"), meta(), fk)
    check("file round trip gives the in-memory decision", res.get("decision") == mem["decision"] == "PROCEED"
          and res.get("k_stage1") == mem["k_stage1"] and abs(res["forks_format_check_not_a_verdict"]["d_verdict"]["sd"]
                                                            - mem["forks_format_check_not_a_verdict"]["d_verdict"]["sd"]) < 1e-9, r.stderr[-200:])


if __name__ == "__main__":
    test_decisions()
    test_controls()
    test_recovery()
    test_rest()
    print(f"\n{'ALL OK' if not FAILS else 'FAILED: ' + '; '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
