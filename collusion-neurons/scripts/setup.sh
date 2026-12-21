#!/usr/bin/env bash
# Download models, generic corpus and neuron-lens labels. Run from collusion-neurons/.
set -euo pipefail
PY=.venv/bin/python
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
$PY - <<'PY'
import json, os
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]:
    print("model", snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"], max_workers=8))
snapshot_download("stdlogits/neuron-lens-qwen3", repo_type="dataset", local_dir="data/neuronlens",
                  allow_patterns=["README.md", "qwen3-4b/mlp_neurons/labels/*", "qwen3-1.7b/mlp_neurons/labels/*",
                                  "qwen3-8b/mlp_neurons/labels/*", "qwen3-4b/docs.parquet"])
if not os.path.exists("data/corpus.json"):
    from datasets import load_dataset
    docs = []
    for i, d in enumerate(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)):
        if i >= 2000: break
        docs.append(d["text"][:1500])
    for i, d in enumerate(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)):
        if i >= 1000: break
        docs.append("\n".join(m["content"] for m in d["messages"])[:1500])
    json.dump(docs, open("data/corpus.json", "w"))
print("setup done")
PY
