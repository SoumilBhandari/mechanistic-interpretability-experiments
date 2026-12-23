#!/usr/bin/env python3
"""Build cloud/delta/f1_backends_frozen.json from an S1 job (stdlib only; addendum 2a).

    f1_make_reference.py S1_backends_<jobid>.json S1_JOB.out S1_freeze_<jobid>.txt OUT

S1's jobs that are already submitted record no GPU or version field, so these are read from the same job's files:
  .out     "driver <version>, <GPU name>, <memory> MiB" (first GPU); "versions {...} [<GPU names>]"; the rows of
           `nvidia-smi topo -m`; the CUDA version is the +cuNNN tag of the torch version
  freeze   the venv's pip freeze: the vllm, torch, flashinfer-python and transformers versions
The GPU count is taken twice, from the topology rows and from torch's device list (the job asserts device_count() == 2
before it lists the names); they must agree. Message fields are split into software and hardware lines as F1's record
is (vllm_backends.split_arch). cross_hardware is true when the GPU is not F1's (A40).
"""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import vllm_backends as B

F1_GPU = "NVIDIA A40"


def one(pattern, text, what):
    hits = re.findall(pattern, text, re.M)
    if len(hits) != 1:
        raise SystemExit(f"f1_make_reference: {len(hits)} {what} lines in the job output, need exactly 1")
    return hits[0]


def parse_out(text):
    """S1's job .out -> (job id, GPU fields, versions of its "versions" line, the two GPU counts)."""
    job = one(r"^code sha \S+ agent-collusion \S+ job (\d+) node ", text, "'code sha ... job'")
    driver, name, memory = one(r"^driver ([\d.]+), ([^,\n]+), (\d+ MiB)$", text, "'driver'")
    versions, names = one(r"^versions (\{.*?\}) (\[.*\])$", text, "'versions'")
    versions, names = ast.literal_eval(versions), ast.literal_eval(names)
    if not names or set(names) != {name}:
        raise SystemExit(f"f1_make_reference: GPU names {names} do not all equal the driver line's {name!r}")
    topo = len(set(re.findall(r"^(GPU\d+)\s", text, re.M)))
    counts = {"gpu_count_topo": topo, "gpu_count_torch": len(names)}
    if topo != len(names):
        raise SystemExit(f"f1_make_reference: nvidia-smi topo lists {topo} GPUs, torch {len(names)}")
    cu = re.search(r"\+cu(\d+)(\d)$", versions.get("torch", ""))
    if not cu:
        raise SystemExit(f"f1_make_reference: no +cuNNN tag in torch version {versions.get('torch')!r}")
    return job, B.gpu_fields([(name, driver, memory)] * len(names), f"{cu[1]}.{cu[2]}"), versions, counts


def parse_freeze(text, seen):
    """pip freeze -> the version fields; they must agree with the job output's versions (seen)."""
    out = {}
    for field, dist in B.VERSIONS.items():
        out[field] = one(rf"^{re.escape(dist)}==(\S+)$", text, f"'{dist}==' (freeze file)")
        if seen.get(dist, out[field]) != out[field]:
            raise SystemExit(f"f1_make_reference: {dist}: freeze file {out[field]!r}, job output {seen[dist]!r}")
    return out


def build(record_path, out_path, freeze_path):
    record_bytes, out_bytes = Path(record_path).read_bytes(), Path(out_path).read_bytes()
    record = json.loads(record_bytes)
    if record.get("schema") != B.SCHEMA or not isinstance(record.get("backends"), dict):
        raise SystemExit(f"f1_make_reference: {record_path} is not a schema {B.SCHEMA} backend record")
    job, gpu, seen, counts = parse_out(out_bytes.decode(errors="replace"))
    for path, want in ((record_path, f"backends_{job}.json"), (freeze_path, f"freeze_{job}.txt")):
        if Path(path).name != want:
            raise SystemExit(f"f1_make_reference: {Path(path).name} is not {want} (the .out is job {job}'s)")
    freeze_bytes = Path(freeze_path).read_bytes()
    backends = B.split_arch(record["backends"])
    for k, v in {**gpu, **parse_freeze(freeze_bytes.decode(), seen)}.items():
        if backends.get(k) not in (None, v):
            raise SystemExit(f"f1_make_reference: {k}: record {backends[k]!r}, job output {v!r}")
        backends[k] = v
    missing = [k for k in B.REQUIRED if not backends.get(k)]
    if missing:
        raise SystemExit(f"f1_make_reference: the reference would lack {', '.join(missing)}")
    return {"schema": B.SCHEMA, "backends": backends, "cross_hardware": gpu["gpu_name"] != F1_GPU,
            "source": {"job": job, **counts,
                       "node_name": one(r"^code sha .* node (\S+)$", out_bytes.decode(errors="replace"), "'node'"), "freeze_sha256": hashlib.sha256(freeze_bytes).hexdigest(), "record_sha256": hashlib.sha256(record_bytes).hexdigest(),
                       "out_sha256": hashlib.sha256(out_bytes).hexdigest()},
            "note": f"S1 job {job}'s actual backend record; GPU fields parsed from its .out, versions from its freeze "
                    f"file. cross_hardware: relative to F1's {F1_GPU}."}


def main(argv):
    if len(argv) != 4:
        raise SystemExit(__doc__)
    ref = build(*argv[:3])
    B.write_atomic(argv[3], ref)
    print(f"f1 reference from job {ref['source']['job']}: GPU {ref['backends']['gpu_name']}, cross_hardware "
          f"{ref['cross_hardware']}")


if __name__ == "__main__":
    main(sys.argv[1:])
