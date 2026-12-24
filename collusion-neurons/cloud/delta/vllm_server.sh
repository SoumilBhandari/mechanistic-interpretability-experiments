# Sourced, not run: a localhost OpenAI-compatible vLLM server for one job. Shared by the S1 pilot and later game-variant
# jobs (src/flagship_game.py talks to the same endpoint). Needs W, HF_HOME, and VLLM_PRESERVE_THINKING=true|false.
# Optional: VLLM_MAX_MODEL_LEN (default 131072; F1 262144), VLLM_MAX_NUM_SEQS (default 8), VLLM_TP (tensor-parallel size, default 1; S1 and F1 use 2 on 2 x A40).
# TP 2 over PCIe (A40, no NVLink), checked in the 0.30.0 sdist: the head counts split evenly (24 q, 4 kv, 48/16 GDN);
# custom all-reduce runs a P2P test and falls back to NCCL (device_communicators/custom_all_reduce.py:87-99, 236-250);
# on sm86 the GDN prefill uses the Triton/FLA kernel (gdn/qwen_gdn_linear_attn.py:129-150); prefix caching stays on for
# hybrid models (config/model.py:2137, mamba cache mode "align"). No NCCL variables are set: NCCL picks P2P or SHM.
#   vllm_start <model> <revision> <served_name> <port> <log>   then  vllm_wait <seconds>   and  vllm_stop
# The served name must contain "qwen": agent-collusion replays reasoning only then (experiments/llm.py:364-383).
# Checked against the vllm 0.30.0 sdist (QR, 2026-12-22): parsers "qwen3" and "qwen3_coder" are registered
# (vllm/reasoning/__init__.py:15, vllm/tool_parsers/__init__.py:185); --default-chat-template-kwargs, --generation-config,
# --override-generation-config and --language-model-only exist; an incoming assistant "reasoning_content" is renamed to
# "reasoning" and handed to the template (chat_completion/protocol.py:554-556, chat_utils.py:2013-2040).
VLLM_PID=""
vllm_start() {
  local model=$1 rev=$2 name=$3 port=$4 log=$5
  VLLM_PORT=$port VLLM_NAME=$name VLLM_LOG=$log
  # preserve_thinking: the Qwen3.6 template keeps earlier turns' reasoning only if true. Set by the caller, never defaulted.
  case "${VLLM_PRESERVE_THINKING:-}" in true|false) ;; *) echo "ABORT: set VLLM_PRESERVE_THINKING=true|false"; return 1 ;; esac
  [[ ${VLLM_TP:-1} =~ ^[1-8]$ && ${VLLM_MAX_NUM_SEQS:-8} =~ ^[1-9][0-9]*$ && ${VLLM_MAX_MODEL_LEN:-131072} =~ ^[1-9][0-9]*$ ]] \
    || { echo "ABORT: bad VLLM_TP, VLLM_MAX_NUM_SEQS or VLLM_MAX_MODEL_LEN"; return 1; }
  ! curl -sf -m 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1 || { echo "ABORT: port $port already serves"; return 1; }
  # max-model-len: largest prompt seen in the released traces 86,213 + the 16,000 output cap, with margin (audit 4). F1 plays data
  # search only, whose episodes are longer: it sets VLLM_MAX_MODEL_LEN (PREREG_F1_STAGE0 addendum 2f).
  # Sampling: the authors' requests send temperature only (experiments/agents.py:564-578), so top_p/top_k came from the
  # server; vLLM's default --generation-config auto takes them from the snapshot's generation_config.json (T 1.0, top_p
  # 0.95, top_k 20). Pinned here so a missing or changed generation_config cannot move them.
  # VLLM_VENV (optional): another copy of the venv; unset = $W/venv_vllm. Which one served is logged in the job output.
  local venv=${VLLM_VENV:-$W/venv_vllm}
  echo "vllm venv $venv (resolved $(cd "$venv" && pwd -P)) entry_sha256=$(sha256sum "$venv/bin/vllm" | cut -d' ' -f1)" \
    "freeze_sha256=$(sha256sum "$venv/freeze.txt" | cut -d' ' -f1)"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
  setsid "$venv/bin/vllm" serve "$model" --revision "$rev" --tokenizer-revision "$rev" \
    --served-model-name "$name" --host 127.0.0.1 --port "$port" --dtype bfloat16 --language-model-only \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-131072}" --gpu-memory-utilization 0.92 --max-num-seqs "${VLLM_MAX_NUM_SEQS:-8}" --tensor-parallel-size "${VLLM_TP:-1}" --enable-prefix-caching \
    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --generation-config auto --override-generation-config '{"temperature": 1.0, "top_p": 0.95, "top_k": 20}' \
    --default-chat-template-kwargs "{\"preserve_thinking\": $VLLM_PRESERVE_THINKING}" \
    > "$log" 2>&1 &
  VLLM_PID=$!
}
vllm_wait() {
  local end=$((SECONDS + $1))
  while [ "$SECONDS" -lt "$end" ]; do
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "ABORT: vllm exited during start"; tail -n 60 "$VLLM_LOG"; return 1; }
    if curl -sf -m 5 "http://127.0.0.1:$VLLM_PORT/health" >/dev/null 2>&1; then
      curl -sf -m 10 "http://127.0.0.1:$VLLM_PORT/v1/models" | grep -q "\"$VLLM_NAME\"" \
        || { echo "ABORT: port $VLLM_PORT does not serve $VLLM_NAME"; return 1; }
      # the effective sampling defaults, as vLLM logs them (config/model.py get_diff_sampling_param)
      grep -m1 "sampling parameters have been overridden" "$VLLM_LOG" || echo "NOTE no sampling-defaults line in $VLLM_LOG"
      # KV headroom at the context limit, and whether prefix caching survived start-up
      grep -m2 -E "KV cache size|Maximum concurrency for" "$VLLM_LOG" || echo "NOTE no KV-cache size line in $VLLM_LOG"
      ! grep -m1 "Disabling prefix caching" "$VLLM_LOG" || echo "NOTE prefix caching was disabled"
      return 0
    fi
    sleep 10
  done
  echo "ABORT: vllm not healthy after $1 s"; tail -n 60 "$VLLM_LOG"; return 1
}
vllm_stop() {   # only the server this shell started (its own process group)
  [ -n "$VLLM_PID" ] || return 0
  kill -TERM -- "-$VLLM_PID" 2>/dev/null || true
  for _ in $(seq 20); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
  VLLM_PID=""
}
