"""Runtime record of the sampler path vLLM 0.30.0 takes on EVERY step. A vLLM general plugin (no vLLM file is edited):
a job puts this directory on the SERVER's PYTHONPATH and sets CN_PROBE_DIR; unset, nothing is patched.

It wraps Sampler._sample_random (vllm/v1/worker/gpu/sample/sampler.py, V2 model runner), which receives the decided
`use_flashinfer` for the step, counts it, and passes every argument through unchanged. vLLM itself logs and exports
nothing about this per-step choice. The wrapped file's sha256 is in the backend lock (../vllm_backends.py).

One file per sampling process, $CN_PROBE_DIR/sampler_<pid>.json, rewritten in place each step:
  native / flashinfer       steps sampled by apply_top_k_top_p + gumbel_sample / by flashinfer_sample
  no_seed / partly_seeded   steps in which no request / only some requests had an explicit seed
read_probe(dir) sums them; it imports only the standard library.
"""
import importlib.abc
import importlib.util
import json
import os
import sys
from pathlib import Path

TARGET = "vllm.v1.worker.gpu.sample.sampler"
KEYS = ("native", "flashinfer", "no_seed", "partly_seeded")
WIDTH = 200


class Counter:
    def __init__(self, directory):
        os.makedirs(directory, exist_ok=True)
        self.fd = os.open(os.path.join(directory, f"sampler_{os.getpid()}.json"), os.O_WRONLY | os.O_CREAT, 0o644)
        self.n = dict.fromkeys(KEYS, 0)
        self.write()

    def write(self):
        os.pwrite(self.fd, json.dumps(self.n).ljust(WIDTH).encode(), 0)

    def add(self, use_flashinfer, seeded):
        """seeded: one bool per request of the step."""
        self.n["flashinfer" if use_flashinfer else "native"] += 1
        some, every = any(seeded), all(seeded)
        self.n["no_seed"] += not some
        self.n["partly_seeded"] += some and not every
        self.write()


def patch(module):
    cls = module.Sampler
    if getattr(cls, "_cn_probe", False):
        return
    original, counter = cls._sample_random, Counter(os.environ["CN_PROBE_DIR"])

    def _sample_random(self, processed_logits, expanded_idx_mapping, idx_mapping_np, pos, top_k, top_p, use_flashinfer):
        counter.add(bool(use_flashinfer), [bool(x) for x in self.sampling_states.seeds_set[idx_mapping_np]])
        return original(self, processed_logits, expanded_idx_mapping, idx_mapping_np, pos, top_k, top_p, use_flashinfer)

    cls._sample_random, cls._cn_probe = _sample_random, True


class Finder(importlib.abc.MetaPathFinder):
    """Patch the sampler module when it is first imported (importing it from a plugin would import it too early)."""

    def find_spec(self, name, path=None, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            patch(module)

        spec.loader.exec_module = exec_module
        return spec


def register():
    """Entry point of the vllm.general_plugins group (called in the engine core and in each worker process)."""
    if not os.environ.get("CN_PROBE_DIR"):
        return
    if TARGET in sys.modules:
        patch(sys.modules[TARGET])
    elif not any(isinstance(f, Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, Finder())


def read_probe(directory):
    """{processes, native, flashinfer, no_seed, partly_seeded}, summed over processes; processes 0 if no file."""
    out = dict.fromkeys(("processes", *KEYS), 0)
    if not directory:
        return out
    for path in sorted(Path(directory).glob("sampler_*.json")):
        for attempt in range(100):                       # a read can meet a rewrite
            try:
                n = json.loads(path.read_text())
                break
            except ValueError:
                if attempt == 99:
                    raise
        out["processes"] += 1
        for k in KEYS:
            out[k] += n[k]
    return out
