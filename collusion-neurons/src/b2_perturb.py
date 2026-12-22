"""B2 in-memory dense builds (PREREG_B2_QUANT.md "Control arms", Amendment 1 E1). MLX; no weight is written to disk.

Per quantised matrix (every tensor with `.scales` in the q4 build), E = dequant(Q(W)) - W in fp32, with Q(W) the q4
build's stored codes/scales/biases and W the fp16 build's weight. Arms, all cast to float16 (the fp16 code path):
  deq     W + E
  mirror  W - E
  G0-G2   W + Gaussian noise, each row (last axis) scaled to that row's RMS of E
  P0-P18  W + E permuted at random within each 64-column quantisation group of each row
The random key is sha256("B2|<arm>|<tensor>|<row chunk>"), so a build does not depend on what ran before it.
"""
import hashlib, json, math, os
import mlx.core as mx

CHUNK_ROWS = 4096          # part of the RNG key: changing it changes the P and G draws
RMS_TOL = 0.01
EMBED = "model.embed_tokens.weight"
N_QUANT = 253              # 36 layers x 7 projections + the tied embedding / output head


def key(arm, name, chunk):
    return mx.random.key(int.from_bytes(hashlib.sha256(f"B2|{arm}|{name}|{chunk}".encode()).digest()[:8], "little"))


def quantised_names(q):
    """Weight names that have `.scales` in the quantised weight dict."""
    return sorted(k[: -len("scales")] + "weight" for k in q if k.endswith(".scales"))


def error(w, q, name, group_size, bits):
    """E = dequant(Q(W)) - W, fp32."""
    base = name[: -len("weight")]
    bias = q.get(base + "biases")
    d = mx.dequantize(q[name], q[base + "scales"].astype(mx.float32),
                      None if bias is None else bias.astype(mx.float32), group_size=group_size, bits=bits)
    assert d.shape == w.shape, (name, d.shape, w.shape)
    e = d.astype(mx.float32) - w.astype(mx.float32)
    mx.eval(e)
    return e


def rms(x, axis=None):
    x = x.astype(mx.float32)
    return mx.sqrt(mx.mean(mx.square(x), axis=axis, keepdims=axis is not None))


def tensor_rms(x, chunk=CHUNK_ROWS):
    total = 0.0
    for s in range(0, x.shape[0], chunk):
        v = mx.sum(mx.square(x[s: s + chunk].astype(mx.float32)))
        mx.eval(v)
        total += float(v.item())
    return math.sqrt(total / x.size)


def perturbation(arm, e, name, group_size, chunk):
    """The fp32 matrix added to W for rows of chunk number `chunk` (e is that chunk of E)."""
    if arm == "deq":
        return e
    if arm == "mirror":
        return -e
    rows, cols = e.shape
    if arm[0] == "G":
        n = mx.random.normal((rows, cols), key=key(arm, name, chunk))
        return n * (rms(e, axis=1) / rms(n, axis=1))
    assert arm[0] == "P", arm
    assert cols % group_size == 0, (name, cols, group_size)
    g = e.reshape(rows, cols // group_size, group_size)
    order = mx.argsort(mx.random.uniform(shape=g.shape, key=key(arm, name, chunk)), axis=-1)
    return mx.take_along_axis(g, order, axis=-1).reshape(rows, cols)


def build_tensor(arm, w, e, name, group_size):
    """float16 W + perturbation, chunked over rows."""
    parts = []
    for c, s in enumerate(range(0, w.shape[0], CHUNK_ROWS)):
        new = (w[s: s + CHUNK_ROWS].astype(mx.float32) +
               perturbation(arm, e[s: s + CHUNK_ROWS], name, group_size, c)).astype(mx.float16)
        mx.eval(new)
        parts.append(new)
    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    mx.eval(out)
    return out


def load_weights(paths):
    """Lazy dict over safetensors files."""
    out = {}
    for p in paths:
        part = mx.load(p)
        assert not set(part) & set(out)
        out.update(part)
    return out


def build_arm(model, arm, fp16_paths, q, group_size=64, bits=4, expect_n=N_QUANT, embed_rows=None, log=None):
    """Replace the quantised matrices of the dense `model` (in memory) with arm `arm`, always starting from the fp16
    files. Returns (info, embed_error): info has per-tensor RMS and row-RMS summaries; embed_error is E restricted to
    `embed_rows` of the tied embedding (the head term), else None."""
    from mlx.utils import tree_flatten
    src = load_weights(fp16_paths)
    names = quantised_names(q)
    assert len(names) == expect_n, (len(names), expect_n)
    assert names.count(EMBED) == 1, "the tied embedding must be perturbed exactly once"
    assert "lm_head.weight" not in src and "lm_head.weight" not in q, "output head is not tied"
    params = dict(tree_flatten(model.parameters()))
    assert set(params) == set(src), "model parameters differ from the fp16 files"
    assert all(n in src for n in names)
    info, embed_error = {}, None
    for i, name in enumerate(names):
        w = src.pop(name)
        assert w.dtype == mx.float16 and w.ndim == 2, (name, w.dtype, w.shape)
        e = error(w, q, name, group_size, bits)
        if name == EMBED and embed_rows is not None:
            embed_error = e[mx.array(embed_rows)]
            mx.eval(embed_error)
        new = build_tensor(arm, w, e, name, group_size)
        e_rms = tensor_rms(e)
        got = tensor_rms(new.astype(mx.float32) - w.astype(mx.float32))
        assert abs(got - e_rms) <= RMS_TOL * e_rms, (arm, name, got, e_rms)
        rows = rms(e, axis=1)
        lo, hi = mx.min(rows), mx.max(rows)
        mx.eval(lo, hi)
        info[name] = dict(e_rms=e_rms, realised_rms=got, ratio=got / e_rms, w_rms=tensor_rms(w),
                          row_e_rms_min=float(lo.item()), row_e_rms_max=float(hi.item()))
        model.load_weights([(name, new)], strict=False)
        del w, e, new, rows
        mx.clear_cache()
        if log and (i + 1) % 50 == 0:
            log(f"build {arm}: {i + 1}/{len(names)} tensors")
    # every other tensor is bit-equal to the fp16 files
    params = dict(tree_flatten(model.parameters()))
    for name in list(src):
        w = src.pop(name)
        assert params[name].dtype == w.dtype and bool(mx.array_equal(params[name], w).item()), ("untouched tensor changed", name)
    return info, embed_error


def record(path, arm, info):
    """Merge one arm's RMS record into results/b2_rms.json (atomic)."""
    d = json.load(open(path)) if os.path.exists(path) else {}
    ratios = [v["ratio"] for v in info.values()]
    d[arm] = dict(n_tensors=len(info), ratio_min=min(ratios), ratio_max=max(ratios), tensors=info)
    with open(path + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(path + ".tmp", path)
