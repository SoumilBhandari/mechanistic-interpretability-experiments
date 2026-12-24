import sys, os, json, glob, hashlib, concurrent.futures as cf
sys.path.insert(0, "src")
import warnings; warnings.filterwarnings("ignore")
import bank_v5_full_read as F, b8p0_lib as L
S = "/private/tmp/claude-501/s/417230943690/scratchpad/rebuild"
os.makedirs(S, exist_ok=True)
F.OUT_DIR = os.path.join(S, "bank_v5_full_read"); F.MANIFEST = os.path.join(S, "manifest.json"); F.KEY = os.path.join(S, "key.json")
F.ThreadPoolExecutor = lambda n: cf.ThreadPoolExecutor(2)
import builtins, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    F.build()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
print("key identical:", sha(F.KEY) == sha(os.path.join("papers", "derived", "bank_v5_full_read_key.json")))
for p in sorted(glob.glob(os.path.join(F.OUT_DIR, "sheet_*.md"))):
    q = os.path.join("results/bank_v5_full_read", os.path.basename(p))
    if sha(p) != sha(q): print("sheet differs", p)
m1, m2 = json.load(open(F.MANIFEST)), json.load(open("results/bank_v5_full_read_manifest.json"))
print("manifest identical except key/script sha fields:", {k for k in m1 if m1[k] != m2[k]})
