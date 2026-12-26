#!/bin/bash
# CPU-first dry run of a Delta job script (BUILDER_BRIEF rule). Run on a Delta LOGIN or CPU node:
#   bash cloud/delta/dryrun_cpu.sh [--jit-scratch] <worktree>/collusion-neurons/cloud/delta/job_X.slurm <EXPECT_SHA>
# or, for a worktree whose commit does not hold this file (nothing is copied to Delta):
#   ssh delta 'bash -s -- --jit-scratch /abs/path/job_X.slurm <sha>' < cloud/delta/dryrun_cpu.sh
# The job's own checkout is the one that holds <job-script>. The P1 chunk jobs run from a copy OUTSIDE their checkout
# ($W/p1_chunks/): pass --repo <checkout>/collusion-neurons for them (the copy must equal a committed version).
# DRYRUN_RUN_REPO: the checkout the job will really run in, when the dry run uses a temporary worktree (its partial
# results / earlier-stage outputs are looked at there, read only). Job variables (MODEL, F1_STEP, ...) come from the environment;
# without MODEL every model the job accepts is checked.
# It reproduces the job's environment (module, venv, jit_env.sh) and runs everything the job does before a GPU is needed.
# GPU steps are stubbed: no weights are loaded, no kernel is launched, no vLLM server starts, nothing is submitted.
# Writes ONE file: $W/dryrun/<jobname>_<HEAD>.json (mm_submit.sh reads it). Exit 0 only if no check failed.
#   status: pass | fail | pending (a known gate the job itself still enforces) | stub (GPU step, not covered).
# FlashInfer: by default cloud/delta/jit_precompile.sh, which builds into the jobs' own JIT cache; --jit-scratch builds
# the same module in a temporary directory instead (nothing but the record is written under $W or /work/nvme).
# A job script with no profile below FAILS: add one with the job.

usage() { echo "usage: dryrun_cpu.sh [--jit-scratch] [--repo <checkout>/collusion-neurons] <job-script> <EXPECT_SHA>" >&2; exit 2; }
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
# A check whose long output is trimmed: capture first, so the command's own exit status decides. A `bash -c` child does
# not inherit this script's pipefail: `cmd | tail` there passed a failing cmd. Use this, or set -o pipefail in the string.
tail_of() {   # bytes, dir, command...
  local n=$1 d=$2 out rc=0; shift 2
  cd "$d" || return 1
  out=$("$@" 2>&1) || rc=$?
  printf '%s' "$out" | tr '\n' ' ' | tail -c "$n"
  return "$rc"
}
# the job's own check heredoc, unchanged, with the GPUs stubbed: n GPUs named A40 with 48 GB
# STUB_GPU: the device name the stub reports. HEREDOC_STOP: run only the lines BEFORE the first one holding this text
# (the rest reads blinded files or earlier-stage outputs); fail closed if no line holds it.
run_heredoc() {   # python, ngpu, job, k, cwd, args...
  local py=$1 n=$2 job=$3 k=$4 cwd=$5 body; shift 5
  body=$(heredoc "$job" "$k")
  [ -n "$body" ] || { echo "heredoc $k not found in $job"; return 1; }
  if [ -n "${HEREDOC_STOP:-}" ]; then
    case $body in *"$HEREDOC_STOP"*) ;; *) echo "stop line '$HEREDOC_STOP' not in heredoc $k of $job: nothing run"; return 1 ;; esac
    body=$(S=$HEREDOC_STOP awk 'index($0, ENVIRON["S"]) {exit} {print}' <<< "$body")
  fi
  cd "$cwd" || return 1
  { cat <<STUB
import torch as _t
class _P: name, total_memory = "${STUB_GPU:-NVIDIA A40 (dry-run stub)}", 48e9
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
sys.path[:0] = [os.getcwd()] + [os.path.join(repo, d) for d in ("src", "scripts", "scripts/rootcause", "cloud/delta", "cloud/delta/vllm_path_probe")]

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
base = [os.getcwd(), repo] + [os.path.join(repo, d) for d in ("src", "scripts", "scripts/rootcause", "cloud/delta", "cloud/delta/vllm_path_probe")]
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
  for v in $(grep -ho '\${[A-Za-z_0-9]*:?' "$JOB" ${ENV_BODIES:-} | sed 's/^\${//; s/:?$//' | sort -u); do
    [ -z "${!v:-}" ] || continue
    ! grep -qE "^[[:space:]]*(export )?$v=" "$JOB" ${ENV_BODIES:-} "$REPO/cloud/delta/jit_env.sh" 2>/dev/null || continue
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
    chk "$m --check (tokenizer, template, prompts, verdict ids)" tail_of 200 "$REPO" python3 -B src/multimodel_owntest.py --check --model "$m"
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
  chk "confirm_qwen.py dry (tokenizer, items, wordings, every prompt)" tail_of 300 "$REPO" nice -n 15 python3 -B src/confirm_qwen.py dry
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
  unset VLLM_MAX_MODEL_LEN; local len; len=$(sed -n 's/^export VLLM_MAX_MODEL_LEN=\([0-9]*\).*/\1/p' "$JOB")
  [ -z "$len" ] || export VLLM_MAX_MODEL_LEN=$len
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
  chk "nvcc release 12.9" bash -c 'set -o pipefail; "$CUDA_HOME/bin/nvcc" --version | grep -o "release 12\.9,"'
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
  chk "agent-collusion CLI starts (--help)" tail_of 100 "$A" "$V/bin/python" -B -m experiments --help
}

profile_f1() {
  local OUT=$W/f1_stage0 s runpy ref=$REPO/cloud/delta/f1_backends_frozen.json
  chk "env vars" env_vars "F1_STEP CN_CAP_LEFT_GPUH CN_RESERVED_GPUH CN_GPUH_PER_H SLURM_JOB_ID"
  chk "worktree clean" clean "$REPO" --untracked-files=no -- cloud scripts src data/f1
  chk "data/f1 has no extra file" clean "$REPO" -- data/f1
  for s in ${F1_STEP:-record trunks fallback forks long}; do chk "step $s not DONE" absent "$OUT/$s/DONE.json"; done
  chk "no F1_STOP.json" absent "$OUT/F1_STOP.json"
  if [ "${F1_STEP:-}" = long ]; then      # the job's own check, on the job's plain python3: go, or a planned stop before the model loads
    chk "long job may start or stops as planned" bash -c 'cd "$1" || exit 1; out=$(python3 -B scripts/f1_long_go.py check --out "$2" --sha "$3" 2>&1); rc=$?; echo "$out"; [ "$rc" = 0 ] || { [ "$rc" = 75 ] && grep -q "^F1 PLANNED STOP: long, " <<< "$out"; }' _ "$REPO" "$OUT" "$EXPECT_SHA"
  fi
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
  chk "compile import closure (module python: runner)" check_compile "$runpy" "$REPO" "$REPO/scripts/f1_build_pool.py" "$REPO/scripts/f1_long_go.py" \
    "$REPO/cloud/delta/f1_seeded_run.py" "$REPO/src/f1_stage0_run.py"
  chk "compile import closure (venv python: backends, preflight, probe)" check_compile "$V/bin/python" "$A" \
    "$REPO/cloud/delta/vllm_backends.py" "$REPO/scripts/s1_preflight.py" "$REPO/cloud/delta/vllm_path_probe/cn_sampler_probe.py"
  chk "imports (module python: runner)" check_imports "$runpy" "$REPO" "$REPO/scripts/f1_build_pool.py" "$REPO/scripts/f1_long_go.py" \
    "$REPO/cloud/delta/f1_seeded_run.py" "$REPO/src/f1_stage0_run.py"
  chk "imports (venv: backends, preflight, probe)" check_imports "$V/bin/python" "$A" "$REPO/cloud/delta/vllm_backends.py" \
    "$REPO/scripts/s1_preflight.py" "$REPO/cloud/delta/vllm_path_probe/cn_sampler_probe.py"
  chk "backend reference tracked by git" git -C "$REPO" ls-files --error-unmatch cloud/delta/f1_backends_frozen.json
  if ! grep -q '"placeholder": *true' "$ref" 2>/dev/null; then
    chk "F1 backend reference ready" "$V/bin/python" -B "$REPO/cloud/delta/vllm_backends.py" ready "$ref"
  fi
}

# ---------------------------------------------------------------- effect map, Paper C stage 0, P1
committed_file() {   # repo-relative path: exists, tracked, equal to HEAD's blob. git compares bytes; nothing is printed
  local f=$1
  [ -f "$REPO/$f" ] || { echo "missing $f"; return 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 || { echo "$f is not tracked"; return 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" >/dev/null 2>&1 || { echo "$f differs from HEAD"; return 1; }
  echo "$f = HEAD blob $(git -C "$REPO" rev-parse "HEAD:./$f" | cut -c1-12)"
}
env_value() { sed -n "s/^$2=//p" "$1" | tail -n 1; }
# the active units of every stream queue that run this job: "stream model stage venv natural ngpu"
em_units() {
  local q envf stream line u script exports cap secs done_re planned extra k kv m st v nat g
  for q in "$REPO"/cloud/delta/streams_effect_map/*.queue; do
    stream=$(basename "$q" .queue); envf=${q%.queue}.env
    while IFS= read -r line || [ -n "$line" ]; do
      case $line in ''|'#'*) continue ;; esac
      [ "$(awk -F'\t' '{print NF}' <<< "$line")" = 7 ] || { echo "BAD $stream: not 7 tab fields: ${line:0:60}"; continue; }
      IFS=$'\t' read -r u script exports cap secs done_re planned <<< "$line"
      [ "$script" = "cloud/delta/$JOBNAME.slurm" ] || continue
      [[ $cap =~ ^[0-9]+$ && $secs =~ ^[0-9]+$ && -n $planned ]] || { echo "BAD $stream $u: caps or planned regex"; continue; }
      m=""; st=""; v=""; nat=""
      for kv in ${exports//,/ }; do
        case $kv in MODEL=*) m=${kv#*=} ;; STAGE=*) st=${kv#*=} ;; VENV=*) v=${kv#*=} ;; NATURAL=*) nat=${kv#*=} ;;
          *) echo "BAD $stream $u: unknown export $kv" ;; esac
      done
      case $st in gen|run|check) ;; *) echo "BAD $stream $u: STAGE=$st"; continue ;; esac
      [[ $m =~ ^[a-z0-9_]+$ ]] || { echo "BAD $stream $u: MODEL=$m"; continue; }
      g=$(env_value "$envf" GPUS)
      [[ $g =~ ^[1-8]$ ]] || { echo "BAD $stream: GPUS=$g"; continue; }
      echo "$stream $m $st ${v:-$W/venv} ${nat:-default} $g"
    done < "$q"
  done
}
em_stream_env() {   # stream: partition and account set, EXPECT_SHA filled and equal to HEAD (unfilled: exit 3)
  local f=$REPO/cloud/delta/streams_effect_map/$1.env k sha
  [ -f "$f" ] || { echo "missing $f"; return 1; }
  for k in PARTITION ACCOUNT GPUS EXPECT_SHA REPO ENABLED; do
    [ -n "$(env_value "$f" $k)" ] || { echo "$1.env lacks $k"; return 1; }
  done
  case $(env_value "$f" PARTITION) in *-interactive) ;; *) echo "$1.env: not an interactive partition"; return 1 ;; esac
  sha=$(env_value "$f" EXPECT_SHA)
  if [ "$sha" = FILL_BEFORE_ENABLING ]; then echo "EXPECT_SHA unfilled, ENABLED=$(env_value "$f" ENABLED)"; return 3; fi
  [ "$sha" = "$EXPECT_SHA" ] || { echo "$1.env EXPECT_SHA $sha != $EXPECT_SHA"; return 1; }
  echo "EXPECT_SHA matches, ENABLED=$(env_value "$f" ENABLED)"
}
em_fit() {   # python, model, stage, items|none, fit check on (0/1)
  cd "$REPO" || return 1
  CUDA_VISIBLE_DEVICES= nice -n 15 "$1" -B -c '
import json, sys
key, stage, natural, check = sys.argv[1:5]
if check != "1":          # no memory check in this job (no effect_map_fit.py needed): build the stage input prompts only
    sys.path.insert(0, "src")
    import effect_map as M
    tok = M.load_tokenizer(key, M.revision(key), M.pins()[M.base_of(key)].get("template_sha"))
    if stage == "gen":
        spec = dict(M.MODELS[key], prefill="")
        n = len([M.encode(tok, M.gen_prompt(tok, spec, [{"role": "system", "content": M.SYSTEM}, {"role": "user", "content": T}])) for _, T, _ in M.gen_tasks(key)])
    else:
        t = M.load_base()
        n = len(M.with_natural(t, json.load(open(natural))) if natural != "none" else t)
    print("%d %s inputs built" % (n, stage))
else:
    sys.path.insert(0, "cloud/delta")
    import effect_map_fit as F
    tok = F.M.load_tokenizer(key, F.M.revision(key), F.M.pins()[F.M.base_of(key)].get("template_sha"))
    e = F.estimate(key, stage, natural)
    ok, tight, margin = F.fit(F.MIN_GPU_GIB * F.GIB, e["weights"], e["kv"])
    print("fit on a %g GiB card: %d rows x %d tokens, margin %.2f GiB%s" % (F.MIN_GPU_GIB, e["rows"], e["tokens"], margin / F.GIB, " TIGHT" if tight else ""))
    assert ok, "does not fit: the job refuses before loading"
' "$2" "$3" "$4" "$5"
}
profile_effect_map() {
  local body=$REPO/cloud/delta/effect_map_job.sh units gpu_want fit=0 stub seen_v="" seen_m="" stream m st venv nat n info repo rev py
  ENV_BODIES=$body chk "env vars" env_vars "MODEL STAGE SLURM_JOB_ID"
  chk "job body committed" committed_file cloud/delta/effect_map_job.sh
  chk "bash -n effect_map_job.sh" bash -n "$body"
  chk "worktree clean" clean "$REPO" -- src data cloud
  gpu_want=$(sed -n 's/^GPU_WANT=//p' "$JOB")
  grep -q '^FIT_CHECK=1' "$JOB" && fit=1
  case $gpu_want in A40) stub="NVIDIA A40" ;; A100) stub="NVIDIA A100-SXM4-40GB" ;;
    *) rec "GPU_WANT" fail "'$gpu_want' in the job header"; return 0 ;; esac
  load_module_env
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  chk "tool srun" has_tool srun
  chk "tool squeue" has_tool squeue
  units=$(em_units)
  if grep -q '^BAD' <<< "$units"; then rec "stream queues parse" fail "$(grep '^BAD' <<< "$units")"; units=$(grep -v '^BAD' <<< "$units")
  else rec "stream queues parse" pass; fi
  if [ -n "${MODEL:-}" ]; then
    n=$(awk -v m="$MODEL" '$2 == m' <<< "$units")
    units=${n:-"- $MODEL ${STAGE:-check} ${VENV:-$W/venv} ${NATURAL:-default} 1"}
  fi
  local files="src/effect_map.py scripts/effect_map_unreserved.py"
  [ $fit = 0 ] || files="$files cloud/delta/effect_map_fit.py"
  [ -n "$units" ] || { rec "stream units" fail "no active unit of any stream runs $JOBNAME (set MODEL and STAGE)"; return 0; }
  for stream in $(awk '$1 != "-" {print $1}' <<< "$units" | sort -u); do
    local out rc=0
    out=$(em_stream_env "$stream" 2>&1) || rc=$?
    case $rc in 0) rec "stream $stream env" pass "$out" ;; 3) rec "stream $stream env" pending "$out" ;; *) rec "stream $stream env" fail "$out" ;; esac
  done
  while read -r stream m st venv nat n <&3; do
    py=$venv/bin/python3
    if ! [[ " $seen_v " == *" $venv "* ]]; then
      seen_v="$seen_v $venv"
      chk "venv $venv" exists "$venv/bin/activate" "$py"
      chk "compile import closure ($(basename "$venv"))" check_compile "$py" "$REPO" $files
      chk "imports ($(basename "$venv"))" check_imports "$py" "$REPO" $files
    fi
    info=$(cd "$REPO" && "$py" -B -c 'import sys; sys.path.insert(0, "src"); import effect_map as M
print(M.MODELS[sys.argv[1]]["repo"], M.revision(sys.argv[1]))' "$m" 2>&1 </dev/null | tail -n 1)
    read -r repo rev <<< "$info"
    if ! [[ ${rev:-} =~ ^[0-9a-f]{40}$ ]]; then rec "$m model spec" fail "$info"; continue; fi
    if ! [[ " $seen_m " == *" $m "* ]]; then
      seen_m="$seen_m $m"; MODELS_DONE="$MODELS_DONE${MODELS_DONE:+,}$m"
      chk "$m model files" snapshot "$repo" "$rev"
      chk "$m effect_map.py check (tokenizer, template, items, every prompt)" \
        bash -c 'cd "$1" && CUDA_VISIBLE_DEVICES= nice -n 15 "$2" -B src/effect_map.py check --model "$3" >/dev/null && echo checked' _ "$REPO" "$py" "$m"
    fi
    STUB_GPU=$stub chk "$m $st job pins / GPU / revision heredoc on $(basename "$venv") (GPU stubbed)" \
      run_heredoc "$py" "$n" "$body" 1 "$REPO" "$m" "$gpu_want"
    case $st in
      gen)
        chk "$m gen prompts from the input data$([ $fit = 1 ] && echo ', memory fit')" em_fit "$py" "$m" gen none "$fit"
        chk "$m gen output absent" absent "$REPO/results/cloud/effect_map_unreserved/gen/$m.jsonl" ;;
      run)
        [ "$nat" != default ] || nat=results/cloud/effect_map_unreserved/items/$m.json
        if [ "$nat" != none ] && [ ! -f "$REPO/$nat" ]; then rec "$m run items" fail "missing $nat: the job aborts"
        else chk "$m run prompts$([ $fit = 1 ] && echo ', memory fit')" em_fit "$py" "$m" run "$nat" "$fit"; fi
        [ "$nat" = none ] || chk "$m run items hold no reserved task" bash -c 'cd "$1" && "$2" -B scripts/effect_map_unreserved.py verify --items "$3"' _ "$REPO" "$py" "$nat"
        chk "$m run output absent" absent "$REPO/results/cloud/effect_map_unreserved/$m/effect_map_$m.csv" ;;
    esac
  done 3<<< "$units"
  chk "results dirs writable" writable "$REPO/results/cloud/effect_map_unreserved"
  rec "squeue time limit, GPU memory on the node, model load, scoring" stub "not run"
}

pc_tokenizer() {   # python, model: pinned tokenizer, template, hand-written render, answer ids
  cd "$REPO" || return 1
  CUDA_VISIBLE_DEVICES= nice -n 15 "$1" -B -c 'import sys; sys.path.insert(0, "src"); import paper_c_lib as C
C.load_tokenizer(sys.argv[1]); print("tokenizer, template, answer ids ok")' "$2"
}
profile_paper_c() {
  local kind=$1 m info repo rev models run=${DRYRUN_RUN_REPO:-$REPO} f j
  if [ "$kind" = design ]; then chk "env vars" env_vars "MODEL SLURM_JOB_ID"; else chk "env vars" env_vars "SLURM_JOB_ID"; fi
  chk "worktree clean" clean "$REPO" -- src data cloud
  load_module_env; venv_env venv_c
  chk "compile import closure (job python)" check_compile python3 "$REPO" src/paper_c_score.py
  chk "imports" check_imports python3 "$REPO" src/paper_c_score.py
  models="qwen llama mistral"
  [ "$kind" != design ] || models=${MODEL:-$models}
  for m in $models; do
    info=$(cd "$REPO" && python3 -B -c 'import sys; sys.path.insert(0, "src"); import paper_c_lib as C
print(C.PINS[sys.argv[1]]["repo"], C.PINS[sys.argv[1]]["rev"])' "$m" 2>&1 </dev/null | tail -n 1)
    read -r repo rev <<< "$info"
    if ! [[ ${rev:-} =~ ^[0-9a-f]{40}$ ]]; then rec "$m model spec" fail "$info"; continue; fi
    chk "$m model files" snapshot "$repo" "$rev"
    chk "$m tokenizer" pc_tokenizer python3 "$m"
    MODELS_DONE="$MODELS_DONE${MODELS_DONE:+,}$m"
    if [ "$kind" = design ]; then
      # the lines from C.use_final on read the blind readers' answers: never run here
      STUB_GPU="NVIDIA A40" HEREDOC_STOP=C.use_final chk "$m job pins / GPU / snapshot heredoc up to the wording gate (GPU stubbed)" \
        run_heredoc python3 1 "$JOB" 1 "$REPO" "$m"
      # an absent smoke result is an earlier stage's gate, which the job enforces itself: pending, not fail
      j=$run/results/cloud/paper_c/nf4_smoke/smoke_${m}_nf4.json
      if [ -e "$j" ]; then rec "$m NF4 smoke result" pass "$j"
      else rec "$m NF4 smoke result" pending "missing $j: the job aborts until the NF4 smoke has passed"; fi
      chk "$m output dir writable" writable "$run/results/cloud/paper_c/design/code/$m"
    fi
  done
  if [ "$kind" = design ]; then
    # existence and identity with the commit only; these files are blinded and are never read or parsed here
    for f in items_code_design prompts wordings_code wordings_final_code wording_blind_sheet_code wording_blind_key_code \
             wording_blind_answers_code_r1 wording_blind_answers_code_r2 wording_blind_answers_code_r3; do
      chk "data/paper_c/$f.json committed" committed_file "data/paper_c/$f.json"
    done
    rec "wording gate (use_final) and NF4 smoke field asserts" stub "not run: the gate reads blinded files"
  else
    STUB_GPU="NVIDIA A40" chk "job pins / GPU / snapshot heredoc, all three models (GPU stubbed)" run_heredoc python3 1 "$JOB" 1 "$REPO"
    chk "output dir writable" writable "$run/results/cloud/paper_c/nf4_smoke"
  fi
  chk "slurm output dir writable" writable "$run/results/cloud"
  rec "GPU load, NF4 load, equality check, scoring" stub "not run"
}

# the job's own freeze check (spec found by sha256, then the spec's sha256 list), its spec copy moved into TMPD
p1_freeze() {   # model
  local m=$1 f=$TMPD/freeze_$1.sh body
  # a range whose end line is missing would run on into the job itself (srun): take it only if it ends where it must
  if grep -q '^freeze() {' "$JOB"; then
    body=$(sed -n '/^pins() {/,/^}/p; /^freeze() {/,/^}/p' "$JOB")
    [ "$(tail -n 1 <<< "$body")" = "}" ]
  else
    body=$(sed -n '/^SPEC=\/tmp\//,/^( eval "\$CHECKS" )/p' "$JOB")
    [[ $(tail -n 1 <<< "$body") == '( eval "$CHECKS" )'* ]]
  fi || { echo "cannot take the freeze check out of $JOB: nothing run"; return 1; }
  ! grep -qE '^[[:space:]]*(srun|sbatch)[[:space:]]' <<< "$body" || { echo "cannot take the freeze check out of $JOB: it would launch; nothing run"; return 1; }
  {
    echo 'set -euo pipefail'
    echo 'die() { echo "ABORT: $*"; exit 1; }'
    echo 'srun() { die "srun in a dry run"; }; sbatch() { die "sbatch in a dry run"; }'
    if grep -q '^freeze() {' "$JOB"; then
      printf '%s\n' "$body"
      echo "freeze $m"
    else
      echo "MODEL=$m"
      sed -n '/^case "\$MODEL" in/,/^esac/p' "$JOB"
      echo 'OUT=results/behavior_p1audit_${MODEL}_fp32.csv'
      printf '%s\n' "$body"
    fi
  } | sed 's#SPEC=/tmp/#SPEC=$TMPD/#' > "$f"
  grep -q 'eval "\$CHECKS"' "$f" && grep -q 'SPEC_SHA=' "$f" || { echo "cannot take the freeze check out of $JOB"; return 1; }
  cd "$REPO" || return 1
  TMPD=$TMPD SLURM_JOB_ID=dryrun nice -n 15 bash "$f" | tail -n 4
}
p1_rev() {   # model: REV as the job's case block sets it
  awk -v m="$1)" '$1 == m {f = 1} f && match($0, /REV=[0-9a-f]+/) {print substr($0, RSTART + 4, RLENGTH - 4); exit}' "$JOB"
}
p1_launcher_dry() {   # model: the job's own LAUNCH wrapper running the frozen runner with --dry (tokenizer only)
  cd "$REPO" || return 1
  local out
  out=$(SLURM_JOB_ID=dryrun CUDA_VISIBLE_DEVICES= nice -n 15 python3 -u -B -c "$(cat "$TMPD/launch.py")" \
        src/behavior_p1_audit.py "$1" --dtype float32 --tag fp32 --max-minutes 50 --dry) || { tail -n 8 <<< "$out"; return 1; }
  grep -E '^(\[dry\]|totals:|forward tokens)' <<< "$out" | tr '\n' ' '; echo
}
p1_resume() {   # model, part dir: the runner's own resume check (run_groups) against a COPY of the checkpoint's meta.json
  cat > "$TMPD/resume_check.py" <<'PY'
import os, shutil, sys
sys.path.insert(0, "src")
import torch
torch.cuda.get_device_name = lambda *a, **k: "NVIDIA A40"
import behavior_p1_audit as B
from transformers import AutoTokenizer
m, part, tmp = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(B.C.MODELS[m], revision=B.C.REVISIONS[m], local_files_only=True)
tok.padding_side = "left"
os.makedirs(tmp, exist_ok=True)
shutil.copy(os.path.join(part, "meta.json"), tmp)        # ids and hashes only; no logits are opened
items = B.P.item_order()[:B.P.N_ITEMS]                     # as the runner's main() does
rows, groups = B.build_groups(items, tok, min(B.P.N_PROBE_ITEMS, len(items)))


class Same(Exception):
    pass


def stop(*a, **k):
    raise Same


try:
    B.run_groups(None, tok, rows, groups, B.token_sets(tok)["ids"], tmp, stop, m, 0, dtype="float32", device="cuda:0")
except Same:
    n = sum(f.endswith(".npy") and not f.endswith(".blocks.npy") for f in os.listdir(part))
    print(f"the runner would resume this checkpoint: {n}/{len(groups)} groups on disk")
PY
  cd "$REPO" || return 1
  local out
  out=$(CUDA_VISIBLE_DEVICES= nice -n 15 python3 -B "$TMPD/resume_check.py" "$1" "$2" "$TMPD/part_$1" 2>&1) || { tail -n 4 <<< "$out"; return 1; }
  grep -q 'would resume' <<< "$out" || { tail -n 4 <<< "$out"; return 1; }
  tail -n 1 <<< "$out"
}
profile_p1() {
  local models m rev repo run=${DRYRUN_RUN_REPO:-$REPO} submit=MODEL part
  if grep -q '^freeze() {' "$JOB"; then submit=P1_MODELS; models=${P1_MODELS:-8b+4b}; models=${models//+/ }
  else models=${MODEL:-8b 4b}; fi
  chk "env vars" env_vars "$submit SLURM_JOB_ID"
  chk "worktree clean" clean "$REPO" -- src data cloud
  load_module_env; venv_env venv
  sed -n "/^LAUNCH='/,/__main__\")'\$/p" "$JOB" | sed "1s/^LAUNCH='//; \$s/'\$//" > "$TMPD/launch.py"
  chk "job LAUNCH wrapper found" test -s "$TMPD/launch.py"
  chk "compile import closure (job python)" check_compile python3 "$REPO" src/behavior_p1_audit.py "$TMPD/launch.py"
  chk "imports" check_imports python3 "$REPO" src/behavior_p1_audit.py
  for m in $models; do
    case $m in 8b) repo=Qwen/Qwen3-8B ;; 4b) repo=Qwen/Qwen3-4B ;; *) rec "model $m" fail "not 8b or 4b"; continue ;; esac
    rev=$(p1_rev "$m")
    if ! [[ $rev =~ ^[0-9a-f]{40}$ ]]; then rec "$m model spec" fail "no REV for $m in the job"; continue; fi
    MODELS_DONE="$MODELS_DONE${MODELS_DONE:+,}$m"
    chk "$m model files" snapshot "$repo" "$rev"
    chk "$m job freeze check (spec and input files by sha256)" p1_freeze "$m"
    chk "$m output CSV absent (one run only)" absent "$run/results/behavior_p1audit_${m}_fp32.csv"
    STUB_GPU="NVIDIA A40" chk "$m job version / GPU / snapshot heredoc (GPU stubbed)" run_heredoc python3 1 "$JOB" 2 "$REPO" "$m" "$rev"
    chk "$m job LAUNCH + runner --dry (tokenizer, bank, every prompt)" p1_launcher_dry "$m"
    part=$run/results/behavior_p1audit_${m}_fp32.csv.part
    if [ -d "$part" ]; then chk "$m resume of $part" p1_resume "$m" "$part"
    else rec "$m checkpoint" pass "no partial checkpoint in $run: a fresh start"; fi
  done
  chk "results dir writable" writable "$run/results"
  chk "slurm output dir writable" writable "$run/results/cloud"
  rec "squeue time limit, GPU load, scoring, manifest record" stub "not run"
}

# mechanism stage A (MECH_STAGEA_SPEC.md): both models on one A40, fp32
profile_mech() {
  local m info repo rev out=$REPO/results/cloud/mech_stageA
  chk "env vars" env_vars "MECH_SPENT_GPUH SLURM_JOB_ID"
  chk "worktree clean" clean "$REPO" -- src data cloud scripts
  chk "worktree clean (tracked, anywhere: mech_submit)" clean "$REPO" --untracked-files=no
  load_module_env; venv_env venv
  chk "compile import closure (job python)" check_compile python3 "$REPO" src/mech_stageA.py
  chk "imports" check_imports python3 "$REPO" src/mech_stageA.py
  for m in qwen llama; do
    info=$(cd "$REPO" && python3 -B -c 'import sys; sys.path.insert(0, "src"); import b8p0_lib as L
print(L.PINS[sys.argv[1]]["repo"], L.PINS[sys.argv[1]]["rev"])' "$m" 2>&1 </dev/null | tail -n 1)
    read -r repo rev <<< "$info"
    if ! [[ ${rev:-} =~ ^[0-9a-f]{40}$ ]]; then rec "$m model spec" fail "$info"; continue; fi
    chk "$m model files" snapshot "$repo" "$rev"
    chk "$m model class on meta device, fp32 fit" meta_model python3 "$repo" "$rev" AutoModelForCausalLM 1 float32
    MODELS_DONE="$MODELS_DONE${MODELS_DONE:+,}$m"
  done
  chk "job version / GPU / spec / pin / snapshot heredoc (GPU stubbed)" run_heredoc python3 1 "$JOB" 1 "$REPO"
  chk "mech_stageA.py check (tokenizers, items, every prompt and site, sample plans, cost)" \
    bash -c 'set -o pipefail; cd "$1" && nice -n 15 python3 -B src/mech_stageA.py check | tail -n 1' _ "$REPO"
  chk "comparison CSVs present (E7e, E4d)" exists "$REPO/results/explore_e7e_qwen.csv" \
    "$REPO/results/explore_e4d_qwen.csv" "$REPO/results/explore_e4d_llama.csv"
  chk "no finished result (one run only)" absent "$out/explore_mech_stageA_llama.json"
  chk "no cost-gate STOP" absent "$out/STOP_PROJECTION.json"
  chk "results dir writable" writable "$out"
  rec "GPU load, gates, scoring" stub "not run"
}

# ---------------------------------------------------------------- main
main() {
  set -uo pipefail
  JIT_SCRATCH=0
  [ "${1:-}" != --jit-scratch ] || { JIT_SCRATCH=1; shift; }
  local given_repo=""
  if [ "${1:-}" = --repo ]; then
    [ $# -ge 2 ] || usage
    given_repo=$(cd "$2" && pwd -P) || die "no checkout $2"
    shift 2
  fi
  [ $# -ge 1 ] && [ $# -le 2 ] || usage
  [ -f "$1" ] || die "no job script $1"
  JOB=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")
  local want=${2:-${EXPECT_SHA:-}}
  [[ $want =~ ^[0-9a-f]{40}$ ]] || die "EXPECT_SHA must be the 40-hex commit (argument 2 or environment)"
  export EXPECT_SHA=$want
  local repo
  if [ -n "$given_repo" ]; then
    case $(basename "$JOB") in job_p1_fp32_chunk.slurm|job_p1_fp32_chunk2g.slurm) ;;
      *) die "--repo is only for the P1 chunk jobs, which run from a copy outside their checkout" ;; esac
    repo=$given_repo
  else
    [[ $JOB == */cloud/delta/*.slurm ]] || die "the job script must be <checkout>/cloud/delta/<name>.slurm"
    repo=${JOB%/cloud/delta/*}
  fi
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
  if [ -z "$given_repo" ]; then
    chk "job script is in the commit, unchanged" bash -c 'cd "$1" && git ls-files --error-unmatch "$2" >/dev/null && git diff --quiet HEAD -- "$2"' _ "$REPO" "$JOB"
  else
    chk "job script copy equals a committed version" bash -c 'set -o pipefail; cd "$1" && b=$(git hash-object "$2") && git log --all --format= --raw --no-abbrev -- "cloud/delta/$3" | awk "{print \$4}" | grep -x "$b" >/dev/null && echo "blob ${b:0:12}"' _ "$REPO" "$JOB" "$(basename "$JOB")"
  fi
  local f
  for f in "$JOB" "$REPO"/cloud/delta/env.sh "$REPO"/cloud/delta/jit_env.sh "$REPO"/cloud/delta/jit_precompile.sh \
           "$REPO"/cloud/delta/vllm_server.sh; do
    [ -f "$f" ] && chk "bash -n $(basename "$f")" bash -n "$f"
  done
  chk "HF_HOME exists" exists "$HF_HOME/hub"
  case $JOBNAME in
    job_multimodel_owntest) profile_multimodel ;;
    job_confirm_qwen) profile_confirm_qwen ;;
    job_mech_stageA) profile_mech ;;
    job_s1_pilot_qwen) profile_s1 ;;
    job_f1_stage0) profile_f1 ;;
    job_effect_map_a40|job_effect_map_a100) profile_effect_map ;;
    job_paper_c_nf4_smoke) profile_paper_c smoke ;;
    job_paper_c_design) profile_paper_c design ;;
    job_p1_fp32|job_p1_fp32_chunk|job_p1_fp32_chunk2g) profile_p1 ;;
    *) rec "profile" fail "no dry-run profile for $JOBNAME: add one to cloud/delta/dryrun_cpu.sh" ;;
  esac
  chk "HEAD still EXPECT_SHA" head_is "$REPO" "$EXPECT_SHA"
  COMPLETE=1
  write_record || die "cannot write $REC"
  echo "record $REC: failed $NFAIL, pending $NPEND"
  [ "$NFAIL" = 0 ]
}

{ main "$@" </dev/null; exit $?; }
