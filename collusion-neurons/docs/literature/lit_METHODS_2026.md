# Discovery methods survey for the 4B/8B collusion-resistance study (as of 2026-12-21)

Status tags: VERIFIED = confirmed in a fetched source or search snippet. UNVERIFIED = inferred or from a snippet not fully read. Compute estimates are my own rough numbers unless noted.

## 1. Transcoders, cross-layer transcoders, attribution graphs

- **Anthropic, "On the Biology of a Large Language Model"** (Transformer Circuits, 2025-03-27). https://transformer-circuits.pub/2025/attribution-graphs/biology.html . VERIFIED. Cross-layer transcoder (CLT) replacement model (~30M features) plus attribution graphs, checked by intervention on the original model. Studied Claude 3.5 Haiku only. Stated limits: insight on ~1/4 of prompts; error nodes uninterpretable; attention patterns left unreplaced; biased case-study sample.
- **Anthropic, "Circuit tracing" methods** (Ameisen et al. 2025). https://transformer-circuits.pub/2025/attribution-graphs/methods.html . VERIFIED as the methods companion.
- **circuit-tracer** (safety-research, open source). https://github.com/safety-research/circuit-tracer and https://pypi.org/project/circuit-tracer/ . VERIFIED. Supports per-layer transcoders (PLT) and CLTs. Listed transcoder sources: Gemma-2 2B (GemmaScope PLTs, CLTs), Llama-3.2 1B (PLT, CLT), **Qwen-3 PLTs by mwhanna at 0.6B, 1.7B, 4B, 8B, 14B**, GPT-OSS 20B (CLT), Gemma-3 270M–27B PT/IT (GemmaScope-2, needs nnsight backend, experimental). Neuronpedia also hosts in-browser graph generation for Qwen3-4B (VERIFIED from Neuronpedia info page snippet). Apple MPS: only mentioned as an example `--device` value; no guidance (VERIFIED). Use `--offload disk|cpu` for memory.
- **mwhanna Qwen3 transcoder collection** (Hanna et al. 2025). https://huggingface.co/collections/mwhanna/qwen-3-transcoders . VERIFIED repos: `mwhanna/qwen3-4b-transcoders`, `mwhanna/qwen3-8b-transcoders` (standard variant), plus `*-lowl0` variants for 0.6B/1.7B/14B. No license, layer count, or width on the collection page (UNVERIFIED). A snippet says ReLU transcoders with hidden size 163840 (UNVERIFIED, single source).
- **EleutherAI Attribute library** also reportedly supports CLTs (UNVERIFIED, from Neuronpedia info snippet).

Enables: attribution graph from the collusion-offer prompt to the refusal/collusion decision in 8B, with features we did not pre-name. This is the closest thing to discovery. Compute: 8B in bf16 is ~16 GB weights before transcoders; on a 36+ GB M-series Mac with disk offload, expect slow per-prompt graphs (UNVERIFIED, my estimate). A cloud GPU (single 24–80 GB) is the safer path for graph sweeps. Qwen3-8B availability: YES via mwhanna PLTs and circuit-tracer. Qwen3-4B: YES.

Gap: no pretrained CLT for Qwen3. Training one is a cloud job (multi-GPU-day scale, UNVERIFIED).

## 2. Model diffing and crosscoders

- **Minder, Dumas, Juang, Chughtai, Nanda, "Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning"**, arXiv:2504.02922, NeurIPS 2025. VERIFIED. Shows standard L1 crosscoders misattribute shared concepts as chat-specific. Fix: BatchTopK crosscoder plus "Latent Scaling" to measure per-latent presence in each model. Tested Gemma-2 2B base vs chat.
- **Dumas, Minder, Nanda, "what we learned trying to diff base and chat models"** (Alignment Forum / LessWrong, June 2025). VERIFIED (from snippet). Reports a simple diff-SAE, trained on chat-minus-base activations, recovers behavioral differences better than the crosscoder.
- **Anthropic crosscoder work** (Templeton et al. 2024, "Sparse crosscoders for cross-layer features and model diffing", transformer-circuits). Not fetched; UNVERIFIED on details here.

Diffing across sizes (4B vs 8B): **not sound as a direct crosscoder.** The models have different residual widths (8B: 4096 VERIFIED from a Qwen3-8B config snippet; 4B hidden size UNVERIFIED, I believe 2560). A crosscoder needs a shared activation space. Options: (a) diff base vs instruct at 8B (same width, same architecture); (b) compare 4B and 8B via behavioral/feature-correlation alignment on a shared prompt set, not a shared dictionary. Recommended: (a). Compute: base and instruct 8B forward passes plus a BatchTopK crosscoder on one layer is a cloud job (single GPU, hours, UNVERIFIED).

## 3. Pretrained SAEs for Qwen3

- **Qwen-Scope** (Qwen team, released 2026-04-30). arXiv:2605.11887. https://arxiv.org/pdf/2605.11887 . VERIFIED: 14 SAE groups across 7 Qwen3 / Qwen3.5 backbones, dense and MoE, open source, HF and ModelScope. Inference-time steering is one use case; no diffing tool. Qwen3-8B-Base: residual-stream SAE, width 64K, top-K 50 and 100, covers all 36 layers (from secondary blog snippets, VERIFIED to the extent of the snippet). Likely repo ID `Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50` or `_L0_100` (UNVERIFIED inference from sibling names). **Gap: Qwen-Scope covers Base models; whether instruct 8B SAEs exist is UNVERIFIED.** Check huggingface.co/Qwen.
- **SAELens** lists pretrained Qwen SAEs (e.g. Qwen3-30B-A3B-Base, Qwen3.5-27B). https://decoderesearch.github.io/SAELens/latest/pretrained_saes/ . Qwen3-8B entry UNVERIFIED.
- **Third-party single-layer SAE**: `asher577/sae_qwen3_8b_L24_d65k_k50` (layer 24, 65K, top-K 50, Qwen3-8B). VERIFIED existence; quality and whether it matches the instruct model UNVERIFIED.
- **Neuronpedia** hosts Qwen3.5 and Qwen-Scope SAEs for browsing (VERIFIED from URL list).
- **Gemma Scope 2** (Google DeepMind, 2025-12-19). Covers Gemma 3 270M–27B, PT and IT, SAEs and skip/cross-layer transcoders, all layers. No Qwen coverage. Useful as a method template and as circuit-tracer backend. Blog: https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior . VERIFIED via snippet.

## 4. Persona vectors and emergent-misalignment directions

- **Chen et al., "Persona Vectors"**, arXiv:2507.21509. VERIFIED existence. Automated extraction of trait directions (evil, sycophancy, hallucination) by contrasting activations under trait-eliciting vs suppressing prompts. Directions can be used for monitoring and steering. Fits a "deceptive/collusive persona" direction if we write an eliciting set.
- **Wang et al., "Persona Features Control Emergent Misalignment"**, arXiv:2506.19823 (v2 2025-10-06). VERIFIED. Finds a toxic-persona SAE feature that most strongly controls emergent misalignment and predicts it. Uses SAE features on a fine-tuned model.
- **Nadaf, "Emergent Misalignment Recruits a Pre-existing Persona Subspace"**, arXiv:2607.21356 (2026-07-23). VERIFIED abstract-level only. Claims a low-rank persona subspace present before fine-tuning; projecting it out removes broad misalignment, injecting it produces dose-dependent misalignment. Not peer reviewed as far as I can tell. Caveat on numbers: taken from snippets, UNVERIFIED in detail.
- **Drake and Eberstadt**, arXiv:2607.04510. Qwen2.5-32B; low-rank LoRA recruits a persona direction, full SFT does not. Abstract-level only, UNVERIFIED in detail. Relevant because it argues method-conditional recruitment.

Compute: persona-vector extraction is cheap (forward passes on a few hundred prompts per trait). Runs on MPS for 4B and 8B. Yield for us: a direction to test for causal role, not a discovery of mechanism by itself.

## 5. Causal-validation standards

- **MIB: A Mechanistic Interpretability Benchmark** (Mueller, Geiger et al.), arXiv:2504.13151, ICML 2025 (PMLR v267). VERIFIED. Two tracks: circuit localization and causal variable localization. Finding: supervised DAS best on causal variables; SAE features no better than neurons there. Attribution and mask optimization best on circuits. A BlackboxNLP 2025 shared task builds on it (VERIFIED from snippet). Mapping to us: adopt its intervention-based faithfulness scoring for any claimed circuit.
- **Hanna et al., "Have Faith in Faithfulness"**, arXiv:2403.17806. VERIFIED. Defines faithfulness as ablating all edges outside the circuit leaves behavior unchanged; uses activation patching as the reference that EAP approximates.
- **RelP: Relevance Patching**, arXiv:2508.21258 (Aug 2025). VERIFIED abstract. Claims activation-patching-quality scores at attribution-patching cost (two forward passes, one backward). Independent replication UNVERIFIED.
- **HAP: hybrid attribution and pruning**, arXiv:2510.03282 (NeurIPS 2025). VERIFIED abstract. EAP filter then edge pruning; reports ~46% faster with faithfulness kept (author-reported).
- **Tigges et al.**, arXiv:2407.10827. Circuit consistency across checkpoints and scales. VERIFIED abstract.

Compute: EAP and RelP are cheap on MPS for 4B and 8B at short prompts. Activation patching sweeps over all heads and MLPs are heavier; feasible on 4B locally, 8B likely cloud or long runs.

## Ranked discovery experiments for our setting

1. **Attribution graph on 8B for one collusion-refusal prompt pair (circuit-tracer, mwhanna 8B PLTs/CLT approximation).** Cost: medium (cloud GPU preferred; ~1 day incl. setup, UNVERIFIED). Yield: highest. Gives unnamed candidate features; tests whether refusal features are shared with generic refusal. Caveat: the 8B PLTs are per-layer; use the 4B graph as a cheap pilot first (4B is on Neuronpedia).
2. **Pilot the same graph on 4B (compliant) vs 8B (resistant) on matched prompts, then diff the feature sets by overlap.** Cost: low-medium (4B on MPS or Neuronpedia). Yield: high for locating "the difference"; reduces the search before experiment 1 at full scale.
3. **Base vs instruct 8B diff via BatchTopK crosscoder or diff-SAE (Minder et al. recipe) on the mid-layers flagged by experiment 2.** Cost: high (cloud; training a crosscoder on one layer, hours on a single GPU, UNVERIFIED). Yield: medium-high; tests whether resistance is a chat-tuning artifact (refusal reuse) rather than a base-model property.
4. **Persona-direction probe: build a collusion vs non-collusion trait set (Chen et al. recipe), measure projection at each layer on 4B and 8B, then causal steering/ablation.** Cost: low (MPS, hours). Yield: medium; a direct test of whether 8B's resistance is a persona-level feature. Ablation of the direction should move the 8B behavior if it is causal.
5. **Refusal-reuse test: project out the known refusal direction (Arditi et al. 2024 style) and re-run the collusion offers on 8B; compare with a random-subspace control and with the persona direction from experiment 4.** Cost: low (MPS for 8B weights if memory allows, otherwise cloud). Yield: high as a falsification test; if refusal ablation does not change resistance, refusal reuse is ruled out. Use MIB-style faithfulness (ablate complement, check behavior) for the write-up.

Not recommended now: training a new Qwen3 CLT from scratch (cost too high for the expected yield), and any cross-size 4B-8B crosscoder (no shared activation space).

## Open items (UNVERIFIED, check before relying on)

- Exact Qwen-Scope 8B repo IDs, layer lists, and whether any instruct-8B SAE exists.
- License of mwhanna Qwen3 transcoders.
- 4B hidden size and layer count (used only for the cross-size argument).
- Compute numbers for circuit-tracer on 8B on MPS with offload.
- Nadaf (2607.21356) and Drake and Eberstadt (2607.04510) full results; only abstract-level read.

## Advisor verification (2026-12-21 14:10)
- VERIFIED from the circuit-tracer README and the HF API: per-layer MLP transcoders exist for Qwen3 0.6B / 1.7B / 4B / 8B / 14B (mwhanna, MIT licence).
- VERIFIED: mwhanna/qwen3-8b-transcoders config.yaml has `model_name: "Qwen/Qwen3-8B"`, the exact checkpoint we score, with hooks `mlp.hook_in` → `mlp.hook_out`. Its features are sparse replacements for our MLP layers, so "which MLP neurons" becomes a tractable question: which transcoder features carry the collusion-vs-benign difference.
- Not yet checked: whether circuit-tracer runs on MPS for 8B, and memory use. Run a tiny smoke test through the runner only.
