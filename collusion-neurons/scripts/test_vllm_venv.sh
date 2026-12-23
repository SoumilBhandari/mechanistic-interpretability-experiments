#!/bin/bash
# vllm_server.sh's VLLM_VENV and the S1 job's venv choice. No model, no GPU, no network; nothing is removed afterwards
# (files stay under $TMPDIR).   bash scripts/test_vllm_venv.sh
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/cn-venv-test.XXXXXX")
pass=0 fail=0
ok() { if [ "$2" = "$3" ]; then pass=$((pass + 1)); else fail=$((fail + 1)); echo "FAIL $1: got '$2' want '$3'"; fi; }
if ! command -v sha256sum >/dev/null; then sha256sum() { shasum -a 256 "$@"; }; export -f sha256sum; fi
mk() {  # <venv dir> <interpreter named in bin/vllm>
  mkdir -p "$1/bin"; printf '#!%s\n' "$2" > "$1/bin/vllm"; echo pkg==1 > "$1/freeze.txt"
  printf '#!/bin/sh\nexit ${FAKE_CHECK_RC:-0}\n' > "$1/bin/python"; chmod +x "$1/bin/python" "$1/bin/vllm"
}
mk "$T/w/venv_vllm" "$T/w/venv_vllm/bin/python"
mk "$T/other" "$T/other/bin/python"

# 1) the argv vllm_start runs; setsid and curl are stand-ins
argv() {  # [VLLM_VENV]
  ( W=$T/w VLLM_PRESERVE_THINKING=false VLLM_TP=2; unset VLLM_VENV VLLM_MAX_NUM_SEQS; [ -z "${1:-}" ] || VLLM_VENV=$1
    curl() { return 1; }; setsid() { printf '%s\n' "$@"; }
    source "$ROOT/cloud/delta/vllm_server.sh"
    vllm_start M R N 1234 "$T/argv.log" > "$T/start.out"; wait ) ; cat "$T/argv.log"
}
want() {  # <venv>: the command as it was before VLLM_VENV
  printf '%s\n' "$1/bin/vllm" serve M --revision R --tokenizer-revision R --served-model-name N --host 127.0.0.1 \
    --port 1234 --dtype bfloat16 --language-model-only --max-model-len 131072 --gpu-memory-utilization 0.92 \
    --max-num-seqs 8 --tensor-parallel-size 2 --enable-prefix-caching --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --generation-config auto --override-generation-config \
    '{"temperature": 1.0, "top_p": 0.95, "top_k": 20}' --default-chat-template-kwargs '{"preserve_thinking": false}'
}
ok "unset argv" "$(argv)" "$(want "$T/w/venv_vllm")"
ok "unset log" "$(grep -c "^vllm venv $T/w/venv_vllm (resolved .*entry_sha256=[0-9a-f]\{64\} freeze_sha256=[0-9a-f]\{64\}" "$T/start.out")" 1
ok "set argv" "$(argv "$T/other")" "$(want "$T/other")"

# 2) both jobs' cache-key sed still finds the command
for j in job_s1_pilot_qwen job_f1_stage0; do
  cmd=$(eval "$(grep '^VLLM_CMD=' "$ROOT/cloud/delta/$j.slurm" | sed 's#"\$REPO/#"$ROOT/#')"; printf '%s' "$VLLM_CMD")
  ok "$j sed" "$(printf '%s\n' "$cmd" | grep -c -e 'setsid "\$venv/bin/vllm" serve' -e '> "\$log"')" 2
done

# 3) both jobs' choice of venv, their own lines with the NVMe root moved into $T
KEY=$(sha256sum "$T/w/venv_vllm/freeze.txt" | cut -c1-16)
N=$T/nvme/venvs/venv_vllm_$KEY
extract() {  # <job>
  sed -n '/^unset VLLM_VENV$/,/^if \[ "\$V" = "\$HDD_V" \]; then phase/p' "$ROOT/cloud/delta/$1.slurm" \
    | sed "s#/work/nvme/bkfk/\${USER:?}#$T/nvme#" > "$T/pick.sh"
}
pick() {  # prints "<V> <VLLM_VENV>"
  ( set -euo pipefail; V=$T/w/venv_vllm VLLM_VENV=/leaked; die() { echo "ABORT: $*" >&2; exit 1; }; phase() { :; }
    source "$T/pick.sh" >/dev/null; echo "$V ${VLLM_VENV:-unset}" )
}
hdd="$T/w/venv_vllm unset"
for job in job_s1_pilot_qwen job_f1_stage0; do
extract "$job"
rm -rf "$T/nvme"
ok "$job extracted" "$(grep -c -e '^if ! check_venv' -e '^check_venv() {' "$T/pick.sh")" 2
ok "no copy" "$(pick)" "$hdd"
mk "$N" "$N/bin/python"
ok "no READY" "$(pick)" "$hdd"
echo wrong > "$N/READY"; ok "wrong key" "$(pick)" "$hdd"
echo "$KEY" > "$N/READY"; ok "ready" "$(pick)" "$N $N"
printf '#!/bin/sh\nexit 1\n' > "$N/bin/python"; ok "copy fails check" "$(pick)" "$hdd"
ok "both fail check" "$(FAKE_CHECK_RC=1 pick 2>&1 | grep -c '^ABORT: version check failed')" 1
printf '#!/bin/sh\nexit 0\n' > "$N/bin/python"
printf '#!%s\n' "$T/w/venv_vllm/bin/python" > "$N/bin/vllm"; ok "entry still on hdd" "$(pick)" "$hdd"
done
# the two jobs' selection lines are the same text (only the version check inside check_venv differs)
sel() { extract "$1"; sed '/^check_venv() {$/,/^}$/d' "$T/pick.sh"; }
ok "same selection" "$(sel job_f1_stage0)" "$(sel job_s1_pilot_qwen)"

# 4) the copy script, with a stand-in interpreter (answers pip freeze; every other call succeeds)
H=$T/h; mkdir -p "$H/w/venv_vllm/bin"; S=$H/w/venv_vllm
printf '#!/bin/sh\n[ "$2" = pip ] && cat "$(dirname "$0")/../freeze.txt"\nexit ${FAKE_PY_RC:-0}\n' > "$S/bin/python"
printf '#!%s\n' "$S/bin/python" > "$S/bin/vllm"; echo pkg==1 > "$S/freeze.txt"; chmod +x "$S/bin/python" "$S/bin/vllm"
D=$H/nvme/venv_vllm_$(sha256sum "$S/freeze.txt" | cut -c1-16)
copy() { W=$H/w NVME_VENVS=$H/nvme bash "$ROOT/cloud/delta/s1_venv_to_nvme.sh" >"$H/copy.out" 2>&1; echo $?; }
ok "copy rc" "$(copy)" 0
ok "copy READY" "$(cat "$D/READY")" "${D##*_}"
ok "copy shebang" "$(head -n 1 "$D/bin/vllm")" "#!$D/bin/python"
ok "source untouched" "$(head -n 1 "$S/bin/vllm")" "#!$S/bin/python"
ok "recheck fails" "$(FAKE_PY_RC=1 copy)" 1
ok "READY withdrawn" "$([ -e "$D/READY" ] && echo there || echo gone)" gone
ok "copy again" "$(copy)" 0

echo "passed $pass failed $fail"; [ "$fail" = 0 ]
