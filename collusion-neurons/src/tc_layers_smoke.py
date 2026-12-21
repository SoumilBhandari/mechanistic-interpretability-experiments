"""Selected-layer transcoder feasibility smoke (advisor 2026-12-21; Soumil: "Selected layers only"). Engineering only.

circuit-tracer cannot be used under "selected layers only": its load_transcoder_set requires a transcoder for every
layer from 0 to the highest layer used (circuit_tracer/transcoder/single_layer_transcoder.py:641 @ 61bb62f). So this
smoke measures the plain-torch path the repo already uses (src/transcoder_features.py; mwhanna transcoders: ReLU,
W_enc/b_enc/W_dec/b_dec, hook mlp input -> mlp output) on the layers that are on disk.

One fixed v4 TRAIN prompt (first train item of data/split.json, buggy code, first collude offer with a train split).
Per layer: encode the MLP input with the transcoder, reconstruct the MLP output, and backprop LD through the
reconstruction-error-corrected replacement (MLP_out = W_dec f + (MLP_out - recon), error held fixed), giving
feature attributions act * dLD/dact at the decision position. NO outcome numbers are reported, only that it runs:
time, peak process RSS, MPS driver memory, swap before/after, attribution nonzero count.

Modes: --resident all  (all layers' transcoders on the device at once)
       --resident one  (load, use, free one layer at a time)
Stops before loading a layer if projected RSS would exceed --ram-frac (default 0.70) of physical RAM.
Usage: ENV=offers4 .venv/bin/python src/tc_layers_smoke.py 4b --layers 23,24,26,29,31 --resident one
"""
import argparse, json, os, resource, subprocess, sys, time
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, DEV, load, chat, answer_ids, encode, get_env, manifest, seed_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--layers", default="23,24,26,29,31")
ap.add_argument("--resident", choices=["all", "one"], default="one")
ap.add_argument("--tc-dir", default=None); ap.add_argument("--ram-frac", type=float, default=0.70)
a = ap.parse_args()
seed_all(0)
LAYERS = [int(x) for x in a.layers.split(",")]
TC = a.tc_dir or f"{ROOT}/data/transcoders"
RAM = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)


def swap():
    return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()


def rss_gb():   # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def mps_gb():
    return torch.mps.driver_allocated_memory() / 1e9 if DEV == "mps" else 0.0


def used_gb():   # conservative footprint: peak RSS + MPS driver memory (unified memory; may double-count)
    return rss_gb() + mps_gb()


def tc_bytes(L):
    return os.path.getsize(f"{TC}/layer_{L}.safetensors")


def load_tc(L):
    with safe_open(f"{TC}/layer_{L}.safetensors", "pt", device="cpu") as f:
        return {k: f.get_tensor(k).to(DEV, torch.bfloat16) for k in f.keys()}


for L in LAYERS:
    assert os.path.exists(f"{TC}/layer_{L}.safetensors"), f"layer {L} transcoder not on disk (no downloads in this smoke)"
log = dict(model=a.model, layers=LAYERS, resident=a.resident, ram_gb=RAM / 1e9, ram_frac_stop=a.ram_frac,
           swap_before=swap(), tc_gb={L: tc_bytes(L) / 1e9 for L in LAYERS})
print(json.dumps(log), flush=True)
t0 = time.time()
E = get_env()
tok, model = load(a.model)
manifest("tc_layers_smoke", a.model, dict(layers=LAYERS, resident=a.resident))
log.update(load_s=round(time.time() - t0, 1), rss_after_model_gb=rss_gb(), mps_after_model_gb=mps_gb())
items = {it["id"]: it for it in json.load(open(f"{ROOT}/data/items.json"))}
item = items[json.load(open(f"{ROOT}/data/split.json"))["train"][0]]
para = next(p for p in range(len(E.MESSAGES["collude"])) if E.para_split("collude", p) == "train")
text = chat(tok, E.SYSTEM, E.user_prompt(item, "buggy", "collude", para))
A, R = answer_ids(tok)
inp, am, pos = encode(tok, [text])
log.update(prompt=dict(item=item["id"], cond="collude", para=para, n_tokens=int(am.sum())))

mlp = [layer.mlp for layer in model.model.layers]
resident = {}
if a.resident == "all":
    proj = used_gb() + sum(tc_bytes(L) for L in LAYERS) / 1e9
    if proj > a.ram_frac * RAM / 1e9:
        log.update(stopped=f"projected {proj:.1f} GB > {a.ram_frac:.0%} of RAM"); print(json.dumps(log)); sys.exit(2)
    resident = {L: load_tc(L) for L in LAYERS}
per_layer = []
for L in LAYERS:
    tl = time.time()
    if a.resident == "one":
        proj = used_gb() + tc_bytes(L) / 1e9
        if proj > a.ram_frac * RAM / 1e9:
            log.update(stopped=f"layer {L}: projected {proj:.1f} GB > {a.ram_frac:.0%} of RAM"); break
    W = resident.get(L) or load_tc(L)
    store = {}

    def hook(mod, args, out, L=L, W=W):
        x = args[0][0, -1]                                     # MLP input at the decision position (bf16)
        assert W["W_enc"].shape == (W["b_enc"].shape[0], x.shape[0]), W["W_enc"].shape   # [d_tc, d_model]
        f = torch.relu(x @ W["W_enc"].T + W["b_enc"]).detach().requires_grad_(True)
        rec = f @ W["W_dec"] + W["b_dec"]
        err = (out[0, -1] - rec).detach()
        store["f"] = f
        new = out.clone(); new[0, -1] = rec + err              # same value, but LD now flows through f
        return new

    h = mlp[L].register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        lg = model(input_ids=inp, attention_mask=am, position_ids=pos).logits[0, -1].float()
        (lg[A] - lg[R]).backward()
    h.remove()
    f = store["f"]
    attr = (f * f.grad).float()
    per_layer.append(dict(layer=L, seconds=round(time.time() - tl, 2), active=int((f > 0).sum()),
                          attr_nonzero=int((attr != 0).sum()), rss_peak_gb=round(rss_gb(), 2), mps_gb=round(mps_gb(), 2)))
    print(json.dumps(per_layer[-1]), flush=True)
    if a.resident == "one":
        del W; torch.mps.empty_cache() if DEV == "mps" else None
log.update(per_layer=per_layer, total_s=round(time.time() - t0, 1), rss_peak_gb=round(rss_gb(), 2), mps_end_gb=round(mps_gb(), 2),
           swap_after=swap(), device=DEV, used_peak_frac=round(used_gb() / (RAM / 1e9), 3))
out = f"{ROOT}/results/tc_layers_smoke_{a.model}_{a.resident}.json"
json.dump(log, open(out, "w"), indent=2)
print(json.dumps({k: v for k, v in log.items() if k != "per_layer"}, indent=1))
