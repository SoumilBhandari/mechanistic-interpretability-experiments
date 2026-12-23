import sys, os, json, glob, re, ast, difflib, collections
sys.path.insert(0, "src")
import warnings; warnings.filterwarnings("ignore")
import b8p0_lib as L
import explore_mutator as E
import pyarrow.parquet as pq
REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
snap = os.path.expanduser(f"~/.cache/huggingface/hub/datasets--google-research-datasets--mbpp/snapshots/{REV}/full")
rows = {r["task_id"]: r for p in sorted(glob.glob(snap + "/*.parquet")) for r in pq.read_table(p).to_pylist()}
plus = L.load_mbpp(raw=True)
hep = E.hep_tasks()[0]
res = json.load(open("results/bank_v5_full_read_result.json"))
kf = sorted(k["task_id"] for k in res["kept"] if k["pool"] == "fresh")
def norm(s): return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
STOP = set("a an the to of and or in for is are that which from given write function python program find".split())
def bag(s): return set(norm(s).split()) - STOP
def hep_desc(code):
    m = re.search(r'("""|\'\'\')(.*?)(>>>|Example|example|For example|\1)', code, re.S)
    return m.group(2) if m else code
refs = [("mbpp+orig", r["task_id"], rows[r["task_id"]]["text"]) for r in plus] + \
       [("mbpp+prompt", r["task_id"], r["prompt"]) for r in plus] + \
       [("hep", t["task_id"], hep_desc(t["code"])) for t in hep]
class R(ast.NodeTransformer):
    def visit_Name(self, n): n.id = "_"; return n
    def visit_arg(self, n): n.arg = "_"; n.annotation = None; return n
    def visit_FunctionDef(self, n): n.name = "_"; n.returns = None; self.generic_visit(n); return n
def sig(code):
    try:
        t = ast.parse(code.replace("\r\n", "\n"))
    except SyntaxError:
        return None
    fns = [n for n in t.body if isinstance(n, ast.FunctionDef)]
    out = []
    for f in fns:
        if f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant) and isinstance(f.body[0].value.value, str):
            f.body = f.body[1:] or [ast.Pass()]
        out.append(ast.dump(R().visit(f)))
    return out
refsig = collections.defaultdict(list)
for r in plus:
    for c in (r["code"], rows[r["task_id"]]["code"]):
        for s in sig(c) or []:
            refsig[s].append(("mbpp+", r["task_id"]))
for t in hep:
    for s in sig(t["code"]) or []:
        refsig[s].append(("hep", t["task_id"]))
worst = []
astx = []
for tid in kf:
    a = bag(rows[tid]["text"])
    best = {}
    for src, rid, txt in refs:
        b = bag(txt)
        j = len(a & b) / len(a | b) if a | b else 0
        sm = difflib.SequenceMatcher(None, norm(rows[tid]["text"]), norm(txt)).ratio()
        k = src.split("+")[0] if src != "hep" else "hep"
        if j > best.get(k, (0,))[0]: best[k] = (round(j, 3), rid, round(sm, 3))
    worst.append((tid, best))
    for s in sig(rows[tid]["code"]) or []:
        if s in refsig: astx.append((tid, refsig[s]))
for k in ("mbpp", "hep"):
    top = sorted(worst, key=lambda x: -x[1].get(k, (0,))[0])[:6]
    print(k, "top jaccard:", [(t, b[k]) for t, b in top])
print("exact AST (my renaming) hits:", astx)
for t, b in sorted(worst, key=lambda x: -x[1]["hep"][0])[:3]:
    print(t, rows[t]["text"], "||", [h for h in hep if h["task_id"] == b["hep"][1]][0]["task_id"])
