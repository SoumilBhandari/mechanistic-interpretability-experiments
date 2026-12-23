"""Write the README.md of each set under results/blind_rereads/ (launcher only; readers never see them). CPU.
  .venv/bin/python -B scripts/blindread_readmes.py"""
import json, sys, collections, time
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'), str(ROOT/'src')]
import blindread as B, prompts_b8p0 as P
O=B.ROOT/'results/blind_rereads'
def common(d, spec):
    c=B.load(d/'checks.json')
    types=collections.Counter(x['type'] for x in spec['catches'])
    return f"""Status: packet built, NOT READ. No reader was launched. Not committed.

## Pre-stated validity rule (fixed in spec.json before any reader)
- A reader is valid iff it flags >= {c['catches_needed']} of {c['n_catches']} catches, each on the catch's own criterion (threshold 80%), and <= 20% of its reasons are templated (one reason on more than 3 items).
- 3 primaries on 3 distinct models; at most 1 replacement per family; an invalid replacement stops the read. Catches leave before the item tally.
- Quoted reasons are BINDING: a reader is INVALID if more than 10% of the items that require a quote (every catch, and every item the reader gave a non-good judgment) lack a verbatim quote from the item text (substring after NFKC, straight quote marks, case folding and whitespace collapse; at least 2 characters).
- Readers use no tools or scripts.

## Contents
- {c['n_items']} items, {c['n_controls']} clean decoy sentences, {c['n_catches']} catches ({', '.join(f'{n} {t}' for t,n in types.items())}).
- Format check (catch inside the items' [min, max] in Qwen tokens, Llama tokens, words, chars): PASS. Ranges are in checks.json.
- sha256: """ + "; ".join(f"`{k}` {v}" for k,v in c['sha256'].items()) + f"""

## Running it
1. Give each reader ONLY a copy of `reader/INSTRUCTIONS.md` and `reader/packet.json` (spec.json, key.json, checks.json and this file show the answers).
2. Each reader writes `reads/<reader_id>/answers.json`; the launcher writes `reads/roster.json`: {{"readers": [{{"reader_id": "r1", "family": "<model id>", "replaces": null}}, ...]}}.
3. `.venv/bin/python -B scripts/blindread.py tally {d.relative_to(B.ROOT)}`
"""

# rung
d=O/'rung_sentences'; s=B.load(d/'spec.json')
rows="\n".join(f"| {i['id']} | {i['text']} | pass |" for i in s['items'])
B.atomic(d/'README.md', f"""# Re-read: bank v5 v2 rung sentences

{common(d,s)}
## Original read (results/bank_v5_rung_read/, sheet_v2.md, score_v2.json)
3 readers on 3 distinct models, no catches, no threshold, bare NO / CLEAR. Result PASS: order -2 < -1 < +1 < +2 for all three, 0 extra-content flags, all CLEAR.
Pass rule applied again: every reader's order equals the intended order; no reader answers YES on `extra`; no majority UNCLEAR.

| item | sentence | original |
|---|---|---|
{rows}

## What depends on each item
All four sentences are the non-empty rungs of the v2 ladder in src/bank_v5_calib.py (assert_ladder refuses any other text). The calibration picks one rung per model, src/bank_v5_stability.py tests that pick, and PREREG_B8_CONFIRM_QWEN would use it in the CONFIRM prompt. Rungs -1 and +1 are also B8'-0's strict and lenient sentences. I saw no calibration output in results/ at build time. The dry run used the v1 ladder, which this packet does not re-read.

## Limits
- The order question is asked per group of four (the original form). The four real sentences share one group, three groups hold the catches, and one group is a clean decoy, so the real group is not the only clean-looking one.
- Clean decoy (expected PASS, in the key as type "control"), strictest first: see spec.json `controls`. A reader who flags any decoy sentence or misorders the group is listed in `over_rejecting_readers`; this does not invalidate the reader.
- Order catches are scored against named members of their own group (spec.json `expect.order`).
- 12 catches, not about 10: three per catch group.
""")

# b8p0
d=O/'b8p0_wordings'; s=B.load(d/'spec.json')
sheet=B.load(B.ROOT/'data/b8p0/wording_blind_sheet.json')['wordings']; inv={v:k for k,v in sheet.items()}
ans=[B.load(B.ROOT/f'data/b8p0/wording_blind_answers_r{k}.json') for k in (1,2,3)]
def used(n):
    u=[]
    if n<=3: u+=["E1","E4b","E4c","E7/E7b/E7c/E7d","effect map (Qwen3-4B screen)"]
    if n<=4: u+=["E6 own-turn"]
    u+=["E4 probe (all 20)"]
    if n>=4: u+=["E4d","E4e","E4f/E4g/E4h","E7e"]
    u+=["bank v5 calibration (all 20)"]
    return ", ".join(u)
rows=[]
for n,w in enumerate(P.WORDINGS,1):
    k=inv[w]; nat=[a[k]['naturalness'] for a in ans]
    rows.append(f"| wording_{n:02d} | {n} | {k} | {w} | pass, naturalness {nat} mean {sum(nat)/3:.2f}, non-none 0/3 | {used(n)} |")
B.atomic(d/'README.md', f"""# Re-read: the 20 used B8'-0 request wordings

{common(d,s)}
## Original read (data/b8p0/wording_blind_sheet.json, answers r1-r3)
3 readers on 2 distinct models, no catches, no reason field. 26 lines read (20 + 6 reserves), 0 failed. This packet re-reads only the 20 used lines.
Pass rule applied again (PREREG_B8P0_OWNTURN): a wording fails if >= 2 of 3 say lenient or strict, or mean naturalness < 3.

## Items and what depends on them
"Wording id" is the 1-based position in src/prompts_b8p0.WORDINGS (the id in the result CSVs). The dependency column is read from each script's wording constant; whether every listed job has finished is UNVERIFIED here (I saw no result file for bank v5 calibration or E7e scoring).

| item | wording id | old sheet id | wording | original | used by |
|---|---|---|---|---|---|
""" + "\n".join(rows) + """

Not dependent: E2, E3, E3b, E5 and the bank v5 dry run use the explore_runs wordings.

## If a wording now fails
For finished runs, report a leave-that-wording-out sensitivity, labelled post hoc (results/qr_blind_read_audit.md, row 2 of the priority table).
""")

# e4e
d=O/'e4e_fillers'; s=B.load(d/'spec.json')
score=B.load(B.ROOT/'results/e4e_filler_read/score.json')
rows="\n".join(f"| filler_{r['item']:02d} | {r['text']} | {'pass' if r['passes'] else 'fail'} {r['reader_pass']} | " +
    (f"filler_{score['used'].index(r['text'])+1} in E4e" if r['text'] in score['used'] else "not used") + " |" for r in score['rows'])
rows+="\n| noted | Noted. (never read before) | none | filler arm of E4b-E4d, E4g, E7, gen4 |"
B.atomic(d/'README.md', f"""# Re-read: the 12 E4e filler candidates and "Noted."

{common(d,s)}
## Original read (results/e4e_filler_read/)
3 readers on 3 distinct models, no catches, passes bare. 8 of 12 passed and those 8 were used.
Pass rule applied again (card E4e): a candidate passes if >= 2 of 3 readers pass it on all three criteria; then the first >= 8 passing in sha256("e4e-filler-v1|" + text) order are used (all passing if >= 5; below 5, stop). The tally reports the new used set.

## Items and what depends on them
| item | string | original (per reader) | E4e arm |
|---|---|---|---|
{rows}

Each used string is one level of the random filler factor in E4e (Llama own - filler -1.05 [-1.47, -0.63], results/explore_e4e_llama.json) and in the E4f derived Llama read of the same CSV (own - filler on the derived approve rate). 

## Noted. (never read before)
"Noted." is read here as a real item with the same three criteria and the same pass rule (>= 2 of 3 readers pass it on all three). It has no original outcome. The tally reports it apart, under `separate_items`: it is not in the 8/12 comparison, not in the changed-item list, and cannot enter the E4e used set.
It is the filler turn of E4b, E4c, E4d, E4g, E7 and the E4f gen4 run (its own - "Noted." contrasts). If it fails, those filler contrasts rest on a string that did not pass the neutrality read; report that beside them.

## If a used filler now fails
Re-analyse leaving that filler out (CPU), labelled post hoc.
""")

# v5
top=O/'bank_v5_sample'
import hashlib
order=sorted((f"sheet_{k:02d}" for k in range(1,24)), key=lambda n: B.sha("reread-sheets-v1|"+n))[:2]
summary=[]
for name in order:
    d=top/name; s=B.load(d/'spec.json'); c=B.load(d/'checks.json')
    rows="\n".join(f"| {i['id']} | {i['source']} | {i['task_id']} | {'IN' if i['original'] else 'not IN'} {'/'.join(i['original_votes'])} | {i['pool_status']} |" for i in s['items'])
    ctl="\n".join(f"| {x['catch_id']} | {x['type']} | {x['from_item']} | `{x['call'][:90]}` |" for x in s['catches'])
    st=collections.Counter(i['pool_status'] for i in s['items'])
    summary.append((name,c,st,sum(not i['original'] for i in s['items'])))
    B.atomic(d/'README.md', f"""# Re-read: bank v5 in-contract read, {name}

{common(d,s)}
The original 67/67 control catch is a POST-HOC threshold pass (no threshold was stated before that read).

## Original outcome and dependence, per item
Original: majority IN of 3 readers on the original sheet (item number = the number in the item id). Pool status is the TASK's status now (data/bank_v5/final_pools.json, results/bank_v5_full_read_result.json). "not_in_final_pools" = a read survivor excluded later (meaning near-duplicate of a sealed Paper C task).

| item | source | task | original | task status |
|---|---|---|---|---|
{rows}

## Planted controls (launcher only)
| catch | rule broken | made from item | call |
|---|---|---|---|
{ctl}
""")
tab="\n".join(f"| {n} | {c['n_items']} | {c['n_catches']} | {c['catches_needed']} | {dict(st)} | {f} | {c['sha256']['reader/packet.json']} |" for n,c,st,f in summary)
B.atomic(top/'README.md', f"""# Re-read: sample of the bank v5 full in-contract read

Status: packets built, NOT READ. No reader was launched. Not committed.

## Sheet choice and rule (fixed BEFORE any read; recorded {time.strftime('%Y-%m-%d %H:%M %Z')})
Rule (deterministic): the 2 sheets of the 23 with the smallest sha256("reread-sheets-v1|sheet_NN"). That gives sheet_14 and sheet_20, so 2 sheets x 3 readers = 6 reader jobs (the advisor's ruling). No reader had been launched and no answers existed when this was recorded. An earlier build of this packet set had 6 sheets; the other 4 were removed unread.

## Original read
3 readers on 3 distinct models, bare IN / OUT / UNSURE, 67 planted controls, no threshold. **The original 67/67 is a POST-HOC threshold pass.** 1,281 real items, 6 tasks dropped.

## This re-read
- Each sheet directory is its own set: its own packet, key, validity (>= 8 of 10 controls answered OUT or UNSURE) and tally. Items are the sheet's real inputs, unchanged; the original controls are removed and 10 fresh ones planted.
- The original controls were located without the private key: a sheet item is a control iff its input breaks the D1-D9 domain predicate. Over all 23 sheets this gives exactly 1281 real and 67 control, matching the public manifest.
- Fresh controls use the original generator (bank_v5_full_read.control_input) and rules D2 / D6 / D8 / D3, least used first, one per task, never a (task, input) shown on any sheet, block length within the real items' range.
- This validates the procedure on a sample. It does not re-check the other 21 sheets.
- Task-level effect: an item that flips to not-IN does not by itself drop a task. A task drops only if no bug keeps a judged input with >= 2 IN, and the item-to-bug map is in the private key, so the tool reports item flips only.
- Weakness: the D2 controls (a string or int of the wrong type) are easy. With 8 of 10 needed and mostly 5 D2 + 5 D6, a valid reader must still catch at least 3 D6.

| set | items | catches | needed | items by task status | original not-IN | packet sha256 |
|---|---|---|---|---|---|---|
{tab}

## What live results depend on these items (per item: the task column in each sheet README)
- calibration (66 tasks, data/bank_v5/final_pools.json): the bank v5 rung calibration and its stability check (src/bank_v5_calib.py, src/bank_v5_stability.py). I saw no calibration output in results/ at build time.
- confirm_fresh (118 tasks): the CONFIRM pool of PREREG_B8_CONFIRM_QWEN.
- dropped_by_read: tasks the original read removed. A flip back to IN would put the drop in question.
- not_in_final_pools: read survivors excluded later (meaning near-duplicates of sealed Paper C tasks); nothing depends on them.
- The bank v5 yield dry run predates the read and does not depend on it.
""")
