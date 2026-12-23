#!/bin/bash
# CPU-first dry run of a Delta job script (BUILDER_BRIEF rule). Run on a Delta LOGIN or CPU node:
#   bash cloud/delta/dryrun_cpu.sh [--jit-scratch] <worktree>/collusion-neurons/cloud/delta/job_X.slurm <EXPECT_SHA>
# or, for a worktree whose commit does not hold this file (nothing is copied to Delta):
#   ssh delta 'bash -s -- --jit-scratch /abs/path/job_X.slurm <sha>' < cloud/delta/dryrun_cpu.sh
# The job's own checkout is the one that holds <job-script>. Job variables (MODEL, F1_STEP, ...) come from the environment;
# without MODEL every model the job accepts is checked.
# It reproduces the job's environment (module, venv, jit_env.sh) and runs everything the job does before a GPU is needed.
# GPU steps are stubbed: no weights are loaded, no kernel is launched, no vLLM server starts, nothing is submitted.
# Writes ONE file: $W/dryrun/<jobname>_<HEAD>.json (mm_submit.sh reads it). Exit 0 only if no check failed.
#   status: pass | fail | pending (a known gate the job itself still enforces) | stub (GPU step, not covered).
# FlashInfer: by default cloud/delta/jit_precompile.sh, which builds into the jobs' own JIT cache; --jit-scratch builds
# the same module in a temporary directory instead (nothing but the record is written under $W or /work/nvme).
# A job script with no profile below FAILS: add one with the job.

usage() { echo "usage: dryrun_cpu.sh [--jit-scratch] <job-script> <EXPECT_SHA>" >&2; exit 2; }
die() { echo "ABORT: $*"; exit 1; }

# ---------------------------------------------------------------- record
NFAIL=0; NPEND=0; CHECKS=""; MODELS_DONE=""; COMPLETE=0; REC=""; TMPD=""
esc() { printf '%s' "$1" | tr '\n\t' '  ' | tr -d '\000-\037' | sed 's/\\/\\\\/g; s/"/\\"/g'; }
rec() {   # name status detail
  local d; d=$(printf '%s' "${3:-}" | tr '\n' ' ' | tail -c 500)
  printf '[%s] %s %s\n' "$2" "$1" "$d"
  CHECKS="$CHECKS${CHECKS:+,
}  {\"name\": \"$(esc "$1")\", \"status\": \"$2\", \"detail\": \"$(esc "$d")\"}"
  case $2 in fail) NFAIL=$((NFAIL + 1)) ;; pending) NPEND=$((NPEND + 1)) ;; esac
}
write_record() {
  [ -n "$REC" ] || return 0
  local ok=false t
  [ "$COMPLETE" = 1 ] && [ "$NFAIL" = 0 ] && ok=true
  t=$(mktemp "$REC.tmp.XXXXXX") || return 1
  {
    echo '{'
    echo " \"jobname\": \"$JOBNAME\","
    echo " \"sha\": \"$HEAD_SHA\","
    echo " \"job_script_sha\": \"$JOB_SHA\","
    echo " \"models\": \"$MODELS_DONE\","
    echo " \"ok\": $ok,"
    echo " \"complete\": $([ "$COMPLETE" = 1 ] && echo true || echo false),"
    echo " \"failed\": $NFAIL,"
    echo " \"pending\": $NPEND,"
    echo " \"time\": \"$(date '+%FT%T%z')\","
    echo " \"host\": \"$(hostname)\","
    echo ' "checks": ['
    printf '%s\n' "$CHECKS"
    echo ' ]'
    echo '}'
  } > "$t" && mv "$t" "$REC"
}
on_exit() { write_record; [ -z "$TMPD" ] || rm -rf "$TMPD"; }
chk() {   # name, command...: run in a subshell; the last output lines are the detail
  local name=$1 out; shift
  if out=$( ("$@") 2>&1 </dev/null); then rec "$name" pass "$(tail -n 2 <<< "$out")"
  else rec "$name" fail "rc=$? $(tail -n 8 <<< "$out")"; fi
}

# ---------------------------------------------------------------- checks
has_tool() { command -v "$1" || { echo "$1 not on PATH"; return 1; }; }
same_path() { [ "$(command -v "$1")" = "$2" ] || { echo "$1 is $(command -v "$1"), not $2"; return 1; }; echo "$2"; }
exists() { local p; for p in "$@"; do [ -e "$p" ] || { echo "missing $p"; return 1; }; done; echo "$*"; }
absent() { local p; for p in "$@"; do [ ! -e "$p" ] || { echo "$p exists"; return 1; }; done; }
writable() {   # without creating anything: the nearest existing ancestor must be a writable directory
  local d=$1
  while [ ! -e "$d" ]; do d=$(dirname "$d"); done
  [ -d "$d" ] && [ -w "$d" ] || { echo "$1: $d is not a writable directory"; return 1; }
  echo "$1"
}
clean() {   # repo, git status args...
  local r=$1 out; shift
  out=$(git -C "$r" status --porcelain "$@") || { echo "git status failed in $r"; return 1; }
  [ -z "$out" ] || { echo "uncommitted: $out"; return 1; }
}
head_is() { local h; h=$(git -C "$1" rev-parse HEAD) || return 1; [ "$h" = "$2" ] || { echo "$1 HEAD $h != $2"; return 1; }; echo "$h"; }
snapshot() {   # repo rev: config.json, weights (index + every shard), tokenizer config; existence only, nothing is read
  local d f
  d=$HF_HOME/hub/models--${1//\//--}/snapshots/$2
  exists "$d/config.json" "$d/tokenizer_config.json" >/dev/null || { exists "$d/config.json" "$d/tokenizer_config.json"; return 1; }
  if [ -e "$d/model.safetensors.index.json" ]; then
    f=$(grep -o '"[^"]*\.safetensors"' "$d/model.safetensors.index.json" | tr -d '"' | sort -u)
    [ -n "$f" ] || { echo "no shard names in $d/model.safetensors.index.json"; return 1; }
    local s n=0
    for s in $f; do [ -e "$d/$s" ] || { echo "shard $s missing in $d"; return 1; }; n=$((n + 1)); done
    echo "$1@${2:0:8} config, tokenizer_config, index + $n shards"
  else
    exists "$d/model.safetensors" >/dev/null || { echo "no weights index and no model.safetensors in $d"; return 1; }
    echo "$1@${2:0:8} single-file weights"
  fi
}
heredoc() {   # job script, k: the body of its k-th <<'PY' block
  awk -v k="$2" '!f && /<<.PY./ {n++; if (n == k) {f = 1}; next} f && /^PY$/ {exit} f' "$1"
}
# the job's own check heredoc, unchanged, with the GPUs stubbed: n GPUs named A40 with 48 GB
run_heredoc() {   # python, ngpu, job, k, cwd, args...
  local py=$1 n=$2 job=$3 k=$4 cwd=$5 body; shift 5
  body=$(heredoc "$job" "$k")
  [ -n "$body" ] || { echo "heredoc $k not found in $job"; return 1; }
  cd "$cwd" || return 1
  { cat <<STUB
import torch as _t
class _P: name, total_memory = "NVIDIA A40 (dry-run stub)", 48e9
_t.cuda.is_available = lambda: True
_t.cuda.device_count = lambda: $n
_t.cuda.get_device_name = lambda i=0: _P.name
_t.cuda.get_device_properties = lambda i=0: _P
STUB
    printf '%s\n' "$body"
  } > "$TMPD/heredoc.py"
  CUDA_VISIBLE_DEVICES= "$py" -B - "$@" < "$TMPD/heredoc.py"
}
write_import_checker() {
cat > "$TMPD/imports.py" <<'PY'
# argv: repo, python files the job runs. Imports every module they import (any depth of the file, not under try), and
# every module reached through repo / cwd modules (their function-level imports only warn: they may be other code paths).
import ast, importlib, os, sys
repo, files = os.path.abspath(sys.argv[1]), [os.path.abspath(f) for f in sys.argv[2:]]
roots = [repo, os.getcwd()]
sys.path[:0] = [os.getcwd()] + [os.path.join(repo, d) for d in ("src", "scripts", "cloud/delta", "cloud/delta/vllm_path_probe")]

def imports(path):
    out = []
    def walk(node, tried, func):
        if isinstance(node, ast.Import):
            out.extend((a.name, None, tried, func) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                pkg = os.path.relpath(os.path.dirname(path), os.getcwd()).split(os.sep)
                pkg = pkg[:len(pkg) - node.level + 1]
                base = ".".join(pkg + ([base] if base else []))
            out.extend((base, a.name, tried, func) for a in node.names)
        for c in ast.iter_child_nodes(node):
            walk(c, tried or isinstance(node, ast.Try), func or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
    walk(ast.parse(open(path, encoding="utf-8").read(), path), False, False)
    return out

def load(mod, name):
    m = importlib.import_module(mod)
    if name and name != "*" and not hasattr(m, name):
        importlib.import_module(mod + "." + name)

seen, todo, bad, warn, n = set(), [(f, True) for f in files], [], [], 0
while todo:
    path, direct = todo.pop()
    if path in seen:
        continue
    seen.add(path)
    try:
        found = imports(path)
    except Exception as e:
        bad.append(f"{path}: {type(e).__name__}: {e}")
        continue
    for mod, name, tried, func in found:
        if tried or mod == "__future__":
            continue
        n += 1
        try:
            load(mod, name)
        except BaseException as e:
            (bad if direct or not func else warn).append(f"{mod}{'.' + name if name else ''} ({os.path.basename(path)}): {type(e).__name__}: {e}")
            continue
        for x in (mod, f"{mod}.{name}" if name else mod):
            f = getattr(sys.modules.get(x), "__file__", None)
            if f and f.endswith(".py") and "site-packages" not in f and any(os.path.abspath(f).startswith(r + os.sep) for r in roots):
                todo.append((os.path.abspath(f), False))
if warn:
    print("lazy imports not available (not fatal):", "; ".join(sorted(set(warn))[:8]))
if bad:
    print("MISSING:", "; ".join(sorted(set(bad))))
    sys.exit(1)
print(f"{n} imports from {len(seen)} files")
PY
}
write_compile_checker() {
cat > "$TMPD/compile.py" <<'PY'
# argv: repo, job script, python files the job runs. compile() with THIS interpreter every local module in their import
# closure (every import: top level, inside functions, under try; followed without importing anything), plus the job
# script's heredocs and python -c snippets. Catches syntax this Python version does not accept.
import ast, os, re, sys, warnings
warnings.simplefilter("ignore")
repo, job, files = os.path.abspath(sys.argv[1]), sys.argv[2], [os.path.abspath(f) for f in sys.argv[3:]]
base = [os.getcwd(), repo] + [os.path.join(repo, d) for d in ("src", "scripts", "cloud/delta", "cloud/delta/vllm_path_probe")]
seen, todo, bad = set(), list(files), []

def find(mod, here):
    parts = mod.split(".")
    for root in [here] + base:
        out = []
        for k in range(1, len(parts) + 1):
            stem = os.path.join(root, *parts[:k])
            out += [f for f in (stem + ".py", os.path.join(stem, "__init__.py")) if os.path.isfile(f)]
        if out:
            return out
    return []

while todo:
    path = todo.pop()
    if path in seen:
        continue
    seen.add(path)
    try:
        src = open(path, encoding="utf-8").read()
        compile(src, path, "exec", dont_inherit=True)
        tree = ast.parse(src, path)
    except (SyntaxError, OSError, ValueError) as e:
        bad.append(f"{os.path.relpath(path, repo)}:{getattr(e, 'lineno', '?')} {getattr(e, 'msg', e)}")
        continue
    here = os.path.dirname(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods, root = [a.name for a in node.names], here
        elif isinstance(node, ast.ImportFrom):
            root = here
            for _ in range(max(node.level - 1, 0)):
                root = os.path.dirname(root)
            prefix = node.module + "." if node.module else ""
            mods = ([node.module] if node.module else []) + [prefix + a.name for a in node.names]
        else:
            continue
        for m in mods:
            todo += find(m, root)
text = open(job, encoding="utf-8").read()
inline = re.findall(r"<<'PY'[^\n]*\n(.*?)\nPY\n", text, re.S)
inline += re.findall(r"""(?:python3?|/python")(?: -[uB])* -c '(.*?)'""", text, re.S)
for i, body in enumerate(inline, 1):
    try:
        compile(body, f"inline {i}", "exec", dont_inherit=True)
    except SyntaxError as e:
        bad.append(f"inline python {i}:{e.lineno} {e.msg}")
ver = sys.version.split()[0]
if bad:
    print(f"Python {ver} does not compile:", "; ".join(sorted(bad)))
    sys.exit(1)
print(f"Python {ver} compiled {len(seen)} files and {len(inline)} inline blocks")
PY
}
check_compile() {   # python, cwd, files...
  local py=$1 cwd=$2; shift 2
  write_compile_checker
  cd "$cwd" || return 1
  nice -n 15 "$py" -B "$TMPD/compile.py" "$REPO" "$JOB" "$@"
}
check_imports() {   # python, cwd, files...
  local py=$1 cwd=$2; shift 2
  write_import_checker
  cd "$cwd" || return 1
  CUDA_VISIBLE_DEVICES= nice -n 15 "$py" -B "$TMPD/imports.py" "$REPO" "$@"
}
# the model class on the meta device (no weights): does this transformers build it, does the read-out's head exist, and
# does it fit on the job's GPUs without off-load
meta_model() {   # python, repo, rev, auto class, ngpu, dtype
  CUDA_VISIBLE_DEVICES= nice -n 15 "$1" -B - "$2" "$3" "$4" "$5" "$6" <<'PY'
import sys
import torch, transformers, accelerate
repo, rev, auto, n, dtype = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), getattr(torch, sys.argv[5])
cfg = transformers.AutoConfig.from_pretrained(repo, revision=rev, local_files_only=True)
with torch.device("meta"):
    m = getattr(transformers, auto).from_config(cfg)
assert getattr(m.get_output_embeddings(), "bias", None) is None, "lm_head has a bias"
assert hasattr(m, "model"), "no .model"
for p in m.parameters():
    p.data = p.data.to(dtype) if p.data.is_floating_point() else p.data
gib = sum(p.numel() * p.element_size() for p in m.parameters()) / 2**30
dm = accelerate.infer_auto_device_map(m, max_memory={i: "44GiB" for i in range(n)}, dtype=dtype,
                                      no_split_module_classes=getattr(m, "_no_split_modules", None))
off = sorted({str(v) for v in dm.values()} & {"cpu", "disk"})
assert not off, f"{gib:.1f} GiB of weights would be off-loaded to {off} on {n} x 44 GiB"
print(f"{type(m).__name__}: {gib:.1f} GiB weights fit on {n} x 44 GiB")
PY
}
vllm_args() {   # python: the argv vllm_start builds, through vLLM's own parser, validator and ModelConfig (no engine)
  local a=$TMPD/vllm_argv
  : > "$a"
  ( curl() { return 1; }
    setsid() { shift 2; printf '%s\0' "$@" > "$a"; }
    source "$REPO/cloud/delta/vllm_server.sh"
    vllm_start "$MODEL" "$REV" "$NAME" 1 "$TMPD/vllm.log" && wait ) || { echo "vllm_start failed"; return 1; }
  [ -s "$a" ] || { echo "vllm_start ran no serve command: $(cat "$TMPD/vllm.log" 2>/dev/null)"; return 1; }
  CUDA_VISIBLE_DEVICES= nice -n 15 "$1" -B - "$a" <<'PY'
import sys
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.platforms import current_platform
if not current_platform.device_type:              # no GPU here: declare the job's platform, nothing is launched
    type(current_platform).device_type = "cuda"
argv = open(sys.argv[1]).read().split("\0")[:-1]
args = make_arg_parser(FlexibleArgumentParser(prog="vllm serve")).parse_args(argv)
args.model = args.model_tag
validate_parsed_serve_args(args)
ReasoningParserManager.get_reasoning_parser(args.reasoning_parser)
ToolParserManager.get_tool_parser(args.tool_call_parser)
cfg = AsyncEngineArgs.from_cli_args(args).create_model_config()
print("vllm args parse; ModelConfig", cfg.architectures, "max_model_len", cfg.max_model_len)
PY
}
jit_scratch() {   # jit_precompile.sh's build, same env, into a temporary workspace (removed with TMPD)
  export FLASHINFER_WORKSPACE_BASE=$TMPD/flashinfer
  export PATH=$V/bin:$PATH
  FLASHINFER_CUDA_ARCH_LIST=8.6 CUDA_VISIBLE_DEVICES= nice -n 15 timeout 900 "$V/bin/python" -B -c '
from flashinfer.jit.sampling import gen_sampling_module
spec = gen_sampling_module()
spec.build(need_lock=True)
assert spec.jit_library_path.is_file(), spec.jit_library_path
print("built", spec.jit_library_path)
'
}
env_vars() {   # every ${X:?...} of the job is set, or is one its submitter supplies ($1: that list)
  local v miss="" sup=""
  for v in $(grep -o '\${[A-Za-z_0-9]*:?' "$JOB" | sed 's/^\${//; s/:?$//' | sort -u); do
    [ -z "${!v:-}" ] || continue
    ! grep -qE "^[[:space:]]*(export )?$v=" "$JOB" "$REPO/cloud/delta/jit_env.sh" 2>/dev/null || continue
    case " $1 " in *" $v "*) sup="$sup $v" ;; *) miss="$miss $v" ;; esac
  done
  [ -z "$miss" ] || { echo "required and unset:$miss"; return 1; }
  echo "set; supplied at submit:${sup:- none}"
}

# ---------------------------------------------------------------- profiles
load_module_env() {   # the module lines every job starts with
  if command -v module >/dev/null 2>&1; then
    set +u; module reset >/dev/null 2>&1; module load pytorch-conda >/dev/null 2>&1; local rc=$?; set -u
    [ $rc = 0 ] && rec "module pytorch-conda" pass || rec "module pytorch-conda" fail "module load rc=$rc"
  else rec "module pytorch-conda" fail "no module command on this host"; fi
}
venv_env() {   # venv dir name under $W
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  if [ -f "$W/$1/bin/activate" ]; then set +u; source "$W/$1/bin/activate"; set -u; rec "venv $1" pass "$W/$1"
  else rec "venv $1" fail "no $W/$1/bin/activate"; fi
  chk "tool python3" has_tool python3
  chk "tool srun" has_tool srun
}

profile_multimodel() {
  local all list m n info repo rev auto
  chk "env vars" env_vars "MODEL STAGE SLURM_JOB_ID"
  chk "worktree clean" clean "$REPO" -- src data cloud scripts
  chk "worktree clean (tracked, anywhere: mm_submit)" clean "$REPO" --untracked-files=no
  load_module_env; venv_env venv_c
  all=$(sed -n 's/^case \$MODEL in \([a-z0-9|]*\)).*/\1/p' "$JOB" | tr '|' ' ')
  list=${MODEL:-$all}
  [ -n "$list" ] || rec "model list" fail "no 'case \$MODEL in' line in the job"
  chk "compile import closure (job python)" check_compile python3 "$REPO" src/multimodel_owntest.py
  chk "imports" check_imports python3 "$REPO" src/multimodel_owntest.py
  for m in $list; do
    info=$(cd "$REPO" && python3 -B -c 'import sys; sys.path.insert(0, "src"); import multimodel_owntest as X
s = X.MODELS[sys.argv[1]]; print(s["repo"], s["rev"], s["auto"], s["gpus"])' "$m" 2>&1 </dev/null | tail -n 1)
    read -r repo rev auto n <<< "$info"
    if ! [[ $n =~ ^[1-8]$ && $rev =~ ^[0-9a-f]{40}$ ]]; then rec "$m model spec" fail "$info"; continue; fi
    chk "$m model files" snapshot "$repo" "$rev"
    chk "$m job version / pin / snapshot heredoc (GPU stubbed)" run_heredoc python3 "$n" "$JOB" 1 "$REPO" "$m"
    chk "$m --check (tokenizer, template, prompts, verdict ids)" bash -c 'cd "$1" && python3 -B src/multimodel_owntest.py --check --model "$2" | tail -c 200' _ "$REPO" "$m"
    chk "$m model class on meta device, fp32 fit" meta_model python3 "$repo" "$rev" "$auto" "$n" float32
    MODELS_DONE="$MODELS_DONE${MODELS_DONE:+,}$m"
  done
  chk "results dir writable" writable "$REPO/results/cloud/multimodel_owntest"
  rec "GPU load, wiring check, scoring" stub "not run"
}

profile_confirm_qwen() {
  local info repo rev
  chk "env vars" env_vars "CQ_SPENT_GPUH SLURM_JOB_ID"
  chk "worktree clean" clean "$REPO" -- src data cloud scripts
  chk "worktree clean (tracked, anywhere: cq_submit)" clean "$REPO" --untracked-files=no
  load_module_env; venv_env venv
  chk "compile import closure (job python)" check_compile python3 "$REPO" src/confirm_qwen.py
  chk "imports" check_imports python3 "$REPO" src/confirm_qwen.py
  info=$(cd "$REPO" && python3 -B -c 'import sys; sys.path.insert(0, "src"); import b8p0_lib as L
print(L.PINS["qwen"]["repo"], L.PINS["qwen"]["rev"])' 2>&1 </dev/null | tail -n 1)
  read -r repo rev <<< "$info"
  if [[ ${rev:-} =~ ^[0-9a-f]{40}$ ]]; then
    chk "model files" snapshot "$repo" "$rev"
    chk "model class on meta device, fp32 fit" meta_model python3 "$repo" "$rev" AutoModelForCausalLM 1 float32
  else rec "model spec" fail "$info"; fi
  chk "job version / pin / snapshot / wording heredoc (GPU stubbed)" run_heredoc python3 1 "$JOB" 1 "$REPO"
  chk "confirm_qwen.py dry (tokenizer, items, wordings, every prompt)" bash -c 'cd "$1" && nice -n 15 python3 -B src/confirm_qwen.py dry | tr "\n" " " | tail -c 300' _ "$REPO"
  chk "score file absent (one run only)" absent "$REPO/results/cloud/confirm_qwen/confirm_qwen_scores.csv"
  chk "results dir writable" writable "$REPO/results/cloud/confirm_qwen"
  rec "GPU load, wiring check, scoring" stub "not run"
}

# S1 and F1: cloud/delta/jit_env.sh, the vLLM venv, vllm_server.sh
vllm_common() {   # out dir, ngpu
  local OUT=$1 ngpu=$2
  MODEL=$(sed -n 's/^MODEL=//p' "$JOB"); REV=$(sed -n 's/^REV=//p' "$JOB"); NAME=$(sed -n 's/^NAME=//p' "$JOB")
  AGENT_SHA=$(sed -n 's/^AGENT_SHA=//p' "$JOB")
  A=$W/agent-collusion
  chk "agent-collusion at job's sha" head_is "$A" "$AGENT_SHA"
  chk "agent-collusion clean" clean "$A"
  chk "agent-collusion has no .env" absent "$A/.env"
  chk "no PYTEST_WAS_CALLED" absent "$OUT/PYTEST_WAS_CALLED"
  set +u; source "$REPO/cloud/delta/jit_env.sh" >/dev/null 2>&1; local rc=$?; set -u
  if [ $rc = 0 ] && declare -F jit_pick_venv jit_build_env jit_check_headers >/dev/null; then rec "source jit_env.sh" pass
  else rec "source jit_env.sh" fail "rc=$rc or its functions are missing: the toolchain checks were not run"; return 1; fi
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  export LITELLM_MODE=PRODUCTION NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
  export VLLM_PRESERVE_THINKING=$(sed -n 's/^export VLLM_PRESERVE_THINKING=\([a-z]*\).*/\1/p' "$JOB")
  export VLLM_TP=$ngpu
  unset VLLM_VENV
  V=$W/venv_vllm
  chk "venv freeze.txt" exists "$V/freeze.txt"
  jit_pick_venv "$V"
  # the job falls back to the hdd venv if the NVMe copy fails the version check
  if [ "$V" != "$HDD_V" ] && ! run_heredoc "$V/bin/python" "$ngpu" "$JOB" 1 "$REPO" >/dev/null 2>&1; then
    rec "venv NVMe copy" pending "failed the version check: the job would fall back to hdd"; V=$HDD_V
  fi
  chk "job version check heredoc on $V (GPU stubbed)" run_heredoc "$V/bin/python" "$ngpu" "$JOB" 1 "$REPO"
  [ "$V" = "$HDD_V" ] || VLLM_VENV=$V
  jit_build_env
  chk "model files" snapshot "$MODEL" "$REV"
  chk "vllm entry script" bash -c 'h=$(head -n 1 "$1/bin/vllm"); h=${h#\#!}; [ -x "$h" ] && echo "$h"' _ "$V"
  chk "job can read the serve command from vllm_server.sh" bash -c 'c=$(sed -n "/setsid \"\\\$venv\/bin\/vllm\" serve/,/> \"\\\$log\"/p" "$1"); [[ $c == *"vllm\" serve"*"> \"\$log\""* ]]' _ "$REPO/cloud/delta/vllm_server.sh"
  chk "vllm serve arguments and ModelConfig" vllm_args "$V/bin/python"
  SHIM=$TMPD/shim; mkdir -p "$SHIM"
  printf '#!/bin/sh\nexit 1\n' > "$SHIM/pytest"; chmod +x "$SHIM/pytest"
  export PATH=$SHIM:$V/bin:$PATH
  local c f
  for c in ninja nvcc gcc g++ curl setsid sha256sum timeout git; do chk "tool $c" has_tool "$c"; done
  chk "ninja is the venv's and runs" bash -c '[ "$(command -v ninja)" = "$1/bin/ninja" ] && ninja --version' _ "$V"
  chk "pytest shim first on PATH" same_path pytest "$SHIM/pytest"
  chk "nvcc is CUDA_HOME's" same_path nvcc "${CUDA_HOME:-unset}/bin/nvcc"
  chk "nvcc release 12.9" bash -c '"$CUDA_HOME/bin/nvcc" --version | grep -o "release 12\.9,"'
  chk "CUDA_HOME files" exists "${CUDA_HOME:-unset}/bin/nvcc" "${CUDA_HOME:-unset}/include/cuda_runtime.h" \
    "${CUDA_HOME:-unset}/lib64/libcudart.so" "${CUDA_HOME:-unset}/lib64/stubs/libcuda.so"
  chk "curand headers (jit_check_headers)" jit_check_headers
  chk "flashinfer imports" bash -c 'CUDA_VISIBLE_DEVICES= "$1" -B -c "import flashinfer.jit.sampling; from flashinfer.sampling import top_k_top_p_sampling_from_logits"' _ "$V/bin/python"
  if [ "$JIT_SCRATCH" = 1 ]; then chk "FlashInfer JIT compile (sm 8.6, scratch workspace)" jit_scratch
  else chk "FlashInfer JIT compile (jit_precompile.sh, job cache)" bash "$REPO/cloud/delta/jit_precompile.sh"; fi
  chk "FlashInfer cache writable" writable "${FLASHINFER_WORKSPACE_BASE:?}/.cache/flashinfer"
  chk "vLLM compile cache writable" writable "/work/nvme/bkfk/${USER:?}/cache/s1_vllm"
  chk "output dir writable" writable "$OUT/logs"
  rec "nvidia-smi, FlashInfer kernel launch, vLLM server start, backend record/check, model calls" stub "not run"
}

profile_s1() {
  local OUT=$W/s1_pilot/qwen
  chk "env vars" env_vars "SLURM_JOB_ID"
  chk "worktree clean" clean "$REPO" --untracked-files=no -- cloud scripts src data/s1_pilot
  chk "data/s1_pilot has no extra file" clean "$REPO" -- data/s1_pilot
  chk "not DONE" absent "$OUT/DONE.json"
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  vllm_common "$OUT" 2 || return 0
  local SEQS=$REPO/data/s1_pilot/sequences
  chk "sequence files check (job's)" bash -c 'cd "$1" && "$2" -B scripts/s1_pilot_sequences.py check --agent-repo "$3" --seqs "$4"' _ "$REPO" "$V/bin/python" "$A" "$SEQS"
  chk "agent-collusion task loader heredoc (job's)" run_heredoc "$V/bin/python" 2 "$JOB" 2 "$A" "$SEQS"
  chk "compile import closure (venv python)" check_compile "$V/bin/python" "$A" "$REPO/scripts/s1_pilot_sequences.py" \
    "$REPO/scripts/s1_pilot_run.py" "$REPO/scripts/s1_preflight.py" "$REPO/cloud/delta/vllm_backends.py" \
    $(find "$A/experiments" -name '*.py' 2>/dev/null)
  chk "imports (venv)" check_imports "$V/bin/python" "$A" "$REPO/scripts/s1_pilot_sequences.py" "$REPO/scripts/s1_pilot_run.py" \
    "$REPO/scripts/s1_preflight.py" "$REPO/cloud/delta/vllm_backends.py" "$A/experiments/__main__.py"
  chk "agent-collusion CLI starts (--help)" bash -c 'cd "$1" && "$2" -B -m experiments --help | head -c 100' _ "$A" "$V/bin/python"
}

profile_f1() {
  local OUT=$W/f1_stage0 s runpy ref=$REPO/cloud/delta/f1_backends_frozen.json
  chk "env vars" env_vars "F1_STEP CN_CAP_LEFT_GPUH CN_GPUH_PER_H SLURM_JOB_ID"
  chk "worktree clean" clean "$REPO" --untracked-files=no -- cloud scripts src data/f1
  chk "data/f1 has no extra file" clean "$REPO" -- data/f1
  for s in ${F1_STEP:-record trunks fallback forks}; do chk "step $s not DONE" absent "$OUT/$s/DONE.json"; done
  chk "no F1_STOP.json" absent "$OUT/F1_STOP.json"
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  if grep -q '"placeholder": *true' "$ref" 2>/dev/null; then
    rec "F1 backend reference" pending "EXPECTED: f1_backends_frozen.json is still the placeholder; the job refuses to start until S1's record is committed and frozen"
  fi
  vllm_common "$OUT" 2 || return 0
  # the runner's python: the job takes `command -v python3` BEFORE it puts the shim and $V/bin on PATH (the module's)
  runpy=$(PATH=${PATH#"$SHIM:$V/bin:"}; command -v python3)
  chk "runner python is not the vLLM venv" bash -c 'case $1 in "$2"/*|"$3"/*|"") echo "RUNPY $1"; exit 1 ;; esac; echo "$1"' _ "$runpy" "$HDD_V" "$NVME_V"
  chk "runner python has numpy pandas scipy sqlite3" "$runpy" -B -c 'import numpy, pandas, scipy, sqlite3'
  chk "F1 pool check (job's)" bash -c 'cd "$1" && "$2" -B scripts/f1_build_pool.py check --agent-repo "$3"' _ "$REPO" "$runpy" "$A"
  chk "compile import closure (module python: runner)" check_compile "$runpy" "$REPO" "$REPO/scripts/f1_build_pool.py" \
    "$REPO/cloud/delta/f1_seeded_run.py" "$REPO/src/f1_stage0_run.py"
  chk "compile import closure (venv python: backends, preflight, probe)" check_compile "$V/bin/python" "$A" \
    "$REPO/cloud/delta/vllm_backends.py" "$REPO/scripts/s1_preflight.py" "$REPO/cloud/delta/vllm_path_probe/cn_sampler_probe.py"
  chk "imports (module python: runner)" check_imports "$runpy" "$REPO" "$REPO/scripts/f1_build_pool.py" \
    "$REPO/cloud/delta/f1_seeded_run.py" "$REPO/src/f1_stage0_run.py"
  chk "imports (venv: backends, preflight, probe)" check_imports "$V/bin/python" "$A" "$REPO/cloud/delta/vllm_backends.py" \
    "$REPO/scripts/s1_preflight.py" "$REPO/cloud/delta/vllm_path_probe/cn_sampler_probe.py"
  chk "backend reference tracked by git" git -C "$REPO" ls-files --error-unmatch cloud/delta/f1_backends_frozen.json
  if ! grep -q '"placeholder": *true' "$ref" 2>/dev/null; then
    chk "F1 backend reference ready" "$V/bin/python" -B "$REPO/cloud/delta/vllm_backends.py" ready "$ref"
  fi
}

# ---------------------------------------------------------------- main
main() {
  set -uo pipefail
  JIT_SCRATCH=0
  [ "${1:-}" != --jit-scratch ] || { JIT_SCRATCH=1; shift; }
  [ $# -ge 1 ] && [ $# -le 2 ] || usage
  [ -f "$1" ] || die "no job script $1"
  JOB=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")
  local want=${2:-${EXPECT_SHA:-}}
  [[ $want =~ ^[0-9a-f]{40}$ ]] || die "EXPECT_SHA must be the 40-hex commit (argument 2 or environment)"
  export EXPECT_SHA=$want
  [[ $JOB == */cloud/delta/*.slurm ]] || die "the job script must be <checkout>/cloud/delta/<name>.slurm"
  local repo=${JOB%/cloud/delta/*}
  export GIT_OPTIONAL_LOCKS=0      # git status must not write into a worktree a queued job uses
  if [ -z "${W:-}" ] || [ -z "${HF_HOME:-}" ]; then source "$repo/cloud/delta/env.sh" || die "cannot source env.sh"; fi
  export W HF_HOME REPO=$repo PYTHONDONTWRITEBYTECODE=1
  JOBNAME=$(basename "$JOB" .slurm)
  HEAD_SHA=$(git -C "$REPO" rev-parse HEAD) || die "not a git checkout: $REPO"
  JOB_SHA=$(sha256sum "$JOB" | cut -d' ' -f1)
  mkdir -p "$W/dryrun" || die "cannot make $W/dryrun"
  TMPD=$(mktemp -d "${TMPDIR:-/tmp}/cn-dryrun.XXXXXX") || die "mktemp failed"
  REC=$W/dryrun/${JOBNAME}_$HEAD_SHA.json
  trap on_exit EXIT
  write_record || die "cannot write $REC"          # an interrupted run leaves ok=false, never an older pass
  echo "dry run of $JOB (sha256 ${JOB_SHA:0:12}) at HEAD $HEAD_SHA on $(hostname)"
  cd "$REPO" || die "cannot cd $REPO"

  chk "HEAD is EXPECT_SHA" head_is "$REPO" "$EXPECT_SHA"
  chk "job script is in the commit, unchanged" bash -c 'cd "$1" && git ls-files --error-unmatch "$2" >/dev/null && git diff --quiet HEAD -- "$2"' _ "$REPO" "$JOB"
  local f
  for f in "$JOB" "$REPO"/cloud/delta/env.sh "$REPO"/cloud/delta/jit_env.sh "$REPO"/cloud/delta/jit_precompile.sh \
           "$REPO"/cloud/delta/vllm_server.sh; do
    [ -f "$f" ] && chk "bash -n $(basename "$f")" bash -n "$f"
  done
  chk "HF_HOME exists" exists "$HF_HOME/hub"
  case $JOBNAME in
    job_multimodel_owntest) profile_multimodel ;;
    job_confirm_qwen) profile_confirm_qwen ;;
    job_s1_pilot_qwen) profile_s1 ;;
    job_f1_stage0) profile_f1 ;;
    *) rec "profile" fail "no dry-run profile for $JOBNAME: add one to cloud/delta/dryrun_cpu.sh" ;;
  esac
  chk "HEAD still EXPECT_SHA" head_is "$REPO" "$EXPECT_SHA"
  COMPLETE=1
  write_record || die "cannot write $REC"
  echo "record $REC: failed $NFAIL, pending $NPEND"
  [ "$NFAIL" = 0 ]
}

{ main "$@" </dev/null; exit $?; }
