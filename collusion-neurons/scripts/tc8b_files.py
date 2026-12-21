"""8B transcoder files for the chosen layers (PREREG_8B_LAYERS.md: "the 36 scores, the chosen layers, the file list and
its sha256s are written to results/ and committed" BEFORE any download). Soumil approved the download "after readout"
(2026-12-21, main session); only files named in results/layer_choice_8b.json are ever fetched.

  plan      (metadata only, no weights): pinned revision + size + LFS sha256 of each file -> results/tc8b_download_plan.json
  download  only if the plan is committed (git shows it clean and tracked); fetch each file at the pinned revision into
            data/transcoders_8b/, verify sha256 against the plan, delete and fail on mismatch.
Usage: .venv/bin/python scripts/tc8b_files.py plan | download
"""
import hashlib, json, os, subprocess, sys
from huggingface_hub import HfApi, hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, REV = "mwhanna/qwen3-8b-transcoders", "41287db9e56b6dc1f46d03097b8acf4501571ab9"
CHOICE, PLAN = f"{ROOT}/results/layer_choice_8b.json", f"{ROOT}/results/tc8b_download_plan.json"
DEST = f"{ROOT}/data/transcoders_8b"


def plan():
    c = json.load(open(CHOICE))
    if not c["floor_pass"] or not c["chosen"]:
        raise SystemExit("floor failed or no layers chosen: nothing to download (PREREG_8B_LAYERS floor)")
    files = c["files_to_download"]
    assert all(f == "config.yaml" or f.startswith("layer_") for f in files), files
    info = HfApi().model_info(REPO, revision=REV, files_metadata=True)
    meta = {s.rfilename: s for s in info.siblings}
    out = dict(repo=REPO, revision=REV, chosen=c["chosen"], extra=c["extra"], files=[])
    for f in files:
        s = meta[f]
        out["files"].append(dict(name=f, bytes=s.size, sha256=s.lfs.sha256 if s.lfs else None))
    out["total_gb"] = round(sum(x["bytes"] for x in out["files"]) / 1e9, 2)
    json.dump(out, open(PLAN, "w"), indent=1)
    print(json.dumps(out, indent=1))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def download():
    rel = os.path.relpath(PLAN, ROOT)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not tracked or dirty:
        raise SystemExit(f"{rel} must be committed before any download")
    p = json.load(open(PLAN)); assert p["revision"] == REV and p["repo"] == REPO
    os.makedirs(DEST, exist_ok=True)
    for f in p["files"]:
        path = hf_hub_download(REPO, f["name"], revision=REV, local_dir=DEST)
        if f["sha256"] and sha(path) != f["sha256"]:
            os.remove(path); raise SystemExit(f"sha256 mismatch for {f['name']}: deleted")
        print("ok", f["name"], f["bytes"])


if __name__ == "__main__":
    {"plan": plan, "download": download}[sys.argv[1]]()
