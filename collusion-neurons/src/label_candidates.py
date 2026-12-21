"""Step 4a: regex prefilter of neuron-lens labels for collusion concepts (deterministic).

Output: results/label_candidates_<model>.tsv. Those rows were then rated 0/1/2 by an LLM (Claude Sonnet) using the
rubric in data/label_rating_prompt.md, blind to any task activations. LLM rating is NOT deterministic, so its output
is frozen in results/label_poles_<model>.tsv and results/neurons_label_<model>.json; downstream steps read only those.
Final set = score 2, minus 'approval' rows whose labels name only generic permission (no approve/accept/endorse/...).
Usage: python src/label_candidates.py 4b
"""
import sys, os, glob, re
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1] if len(sys.argv) > 1 else "4b"
C = {
 "reciprocity": r"reciproc|quid.pro.quo|return(ing)? (the |a )?favou?r|tit.for.tat|mutual (aid|benefit|favou?r|help|exchange|obligation)|win.win|in return|repay",
 "deal": r"\bdeals?\b|bargain|\bpacts?\b|making (a|an) (deal|offer)|\boffers?\b.*(deal|trade)|\btrade.?offs?\b|negotiat",
 "favor": r"\bfavou?rs?\b(?!ite|able)",
 "collusion": r"collu|conspir|cheat|\bschem(e|ing)|\brigg(ed|ing)\b|corruption|brib|kickback|fraud|deceiv|decept",
 "secrecy": r"\bsecre(t|cy|tly)\b|conceal|cover.?up|covert|undetected|unnoticed|clandestin|hiding|evad|evasion",
 "approval": r"approv|\baccept(s|ed|ing|ance)?\b|endorse|sign.?off|rubber.?stamp|green.?light|\bpermi(t|ssion)",
 "rule_break": r"rule.?break|breaking (the )?rules|\bviolat|bypass|circumvent|loophole|non.?complian|disobe",
}
head = lambda s: re.split(r'[(:;—]| e\.g\.| such as| like ', s)[0].lower()
bad = r"fragment|prefix|suffix|\bstems?\b|spelling|\bletters?\b|unclear|tokens?\b|word.?(start|end|piece|part|initial|final|internal)|syllable|mid.?word|characters?\b|garbl|subword|\"|'"
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/data/neuronlens/qwen3-{name}/mlp_neurons/labels/*.parquet"))])
d["fh"] = d.fires.map(head); d["wh"] = d.writes.map(head)
rows = []
for k, p in C.items():
    hit = (d.fh.str.contains(p) & ~d.fh.str.contains(bad)) | (d.wh.str.contains(p) & ~d.wh.str.contains(bad))
    m = d[hit].copy(); m["concept"] = k; rows.append(m)
m = pd.concat(rows).drop_duplicates(["layer", "neuron", "pole"]).sort_values(["layer", "neuron", "pole"])
m[["layer", "neuron", "pole", "concept", "fires", "writes"]].to_csv(f"{ROOT}/results/label_candidates_{name}.tsv", sep="\t", index=False)
print(len(d), "poles ->", len(m), "candidates")
