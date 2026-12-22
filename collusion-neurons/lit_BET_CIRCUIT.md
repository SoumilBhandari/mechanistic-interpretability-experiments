# Literature check for B6: feature circuit of an LLM code-review verdict across Qwen3 0.6B-14B

Date: 2026-12-21. Scope: the four asks in the de-risk brief (binary-decision circuits, scale within a family, limits of transcoders and attribution graphs, compute). Reading rule: full texts via arxiv.org/html or official pages where fetched; anything not fetched is marked ABSTRACT-ONLY (search snippet or abstract page only). Quotes are from WebFetch extractions, which were capped at 125 characters per quote, so wording should be checked against the source before any paper cites it.

## Sources and read status

| Ref | Source | Status |
|---|---|---|
| A | Ameisen et al. 2025, "Circuit Tracing: Revealing computational graphs in language models", transformer-circuits.pub/2025/attribution-graphs/methods.html | Read in two extraction passes covering about 200k of 207k characters. Limitations section read. Treat as near-full text. |
| B | Hanna and Ameisen 2026, "Latent Planning Emerges with Scale", arXiv:2604.12493 (submitted 14 Apr 2026) | PARTIAL. Main body and Sections 1-5 read via arxiv.org/html. Circuit-method details, abstract verbatim and limitations were NOT retrievable (the extraction started partway through Appendix D). Abstract read via arxiv.org/abs, as a summary, not verbatim. |
| C | Patel, Zhang, Hu 2026, "LLMs Can Annotate Attribution Graphs", arXiv:2608.02632v1 | PARTIAL. Main body read. Appendices B.5-F and references not read. |
| D | 2026, "Circuit Tracing in Vision-Language Models", arXiv:2602.20330 | Read. Appears to be full text, figures are images. Gemma-3-4B, own per-layer transcoders, not Qwen. |
| E | Hanna et al. 2025, "Circuit-Tracer: A New Library for Finding Feature Circuits", BlackboxNLP 2025, pp. 239-249 | ABSTRACT-ONLY (search snippet). PDF not fetched. |
| F | circuit-tracer README, github.com/safety-research/circuit-tracer | Read (official repo). Supported models and config options. |
| G | Hugging Face collection mwhanna/qwen-3-transcoders | Read (collection page, not per-file). |
| H | Gemma Scope 2, DeepMind blog, 19 Dec 2025 | ABSTRACT-ONLY, blog post. No arXiv preprint or model card was found. |
| I | arXiv:2601.22594 "Language Model Circuits Are Sparse in the Neuron Basis"; arXiv:2605.25603 "Detecting Unfaithful CoT via Circuit-Guided..."; arXiv:2601.12879; arXiv:2510.08613 GraphGhost | ABSTRACT-ONLY (search snippets). Not fetched. |
| J | "Quarter of prompts" claim (Ameisen limitations) | Secondary source only (a course summary). Not confirmed in A. Do not cite as Anthropic's wording. |

## (1) Attribution-graph or circuit studies of binary decisions, in open models

**Closest prior work: B (Hanna and Ameisen 2026).** This is the most important finding. B already runs transcoder feature circuits with circuit-tracer on the Qwen-3 family at 0.6B, 1.7B, 4B, 8B and 14B. Section 4.1 (quoted): "We study planning in 5 models from the Qwen-3 family (0.6B, 1.7B, 4B, 8B, 14B". The tasks include binary choices: a/an, is/are and el/la, where the planned word determines the correct form. Section 4.2 notes "small models (0.6-1.7B) always predict the majority class". Features are labelled by top activations and vocabulary effects, and causally tested by ablation and upweighting. Section 3 says transcoders are used "because they are trained to compute representations that are sparse and monosemantic." The paper also says the scale trend is "latent planning ability increases with scale" (abstract, read as a summary). So a Qwen3 0.6B-14B transcoder-circuit scale study with a binary forced choice already exists. B6 must not present the scale-across-Qwen3 design as new.

**Other binary or judgement studies: none found.** C is an annotation-automation paper on Gemma-2-2B and uses Gemma Scope transcoders. Its validation tasks are selection tasks (pick the matching feature or snippet), not verdicts. Its screening judge is a filter, not a studied task. D is on Gemma-3-4B VLM image-QA. None studies APPROVE/REJECT, refusal or yes/no verification with attribution graphs.

**Gemma Scope 2 (H, ABSTRACT-ONLY):** Released 19 Dec 2025 by DeepMind. It covers SAEs and transcoders for all Gemma 3 sizes, 270M to 27B. The blog says it includes "skip-transcoders and cross-layer transcoders". The circuit-tracer README (F) says Gemma-3 PLTs are available in a mwhanna HF collection, `mwhanna/gemma-scope-2-transcoders-circuit-tracer`, and requires the `nnsight` backend. So a Gemma 3 comparison is possible, but Gemma 3 and Qwen3 are different families. A cross-family check would be a separate bet.

## (2) How circuits change with model size within one family

- **B** is the only within-family size study found, and it is for planning, not verdicts. Its scale claim is the headline result. The abstract summary says larger models have features for the planned word (for example "accountant", giving "an" rather than "a"), and that even at 14B "planning multiple tokens ahead is rare". This is evidence that the scale story has a precedent, and that the planning task is a related but different decision type.
- Other found work is single-model: A (Claude 3.5 Haiku, biology paper), C and D (single models). No paper compares verdict circuits across Qwen3 sizes.

## (3) Known limits: reconstruction error, error nodes, faithfulness

From A (Limitations, quoted via extraction):
- "Our cross-layer transcoders fail to fully reconstruct the activations of the model."
- The failure "manifests as 'error nodes,' which provide input to other nodes but receive no input themselves".
- "We only explain a portion of model computation, and much remains hidden."
- Attention: "We don't explain how attention patterns are computed by QK-circuits." And: "Until we can fix this, our attribution graphs will 'miss the story' in cases where attention plays a critical role." Also: "in these cases we often have high graph scores but that the graph is largely mediated by attention which we do not explain".
- Faithfulness: "When we replace MLP computation with transcoders, how confident are we that they're using the same mechanisms" is posed as the core open question.
- Evaluation: "Due to the expense of graph generation, we used a dataset size of n=260 for graph evaluation."
- The "satisfying insight for about a quarter of prompts" claim (J) could not be confirmed in A's text and should be checked in the full paper.

From D (Section 3.1, 4.1, 7): the error node is "included as a separate error node in the circuit graph"; the per-layer design "cannot capture cross-layer superposition"; the authors "frequently observe many near-duplicate visual features firing in attribution graphs"; and "does not investigate in detail regarding specific choices of the transcoder configuration". No quantitative faithfulness metric for circuits is given. Circuit validation is qualitative (steering and patching).

From C (Section 6): one model, one transcoder suite, a limited task set, one annotator. The grouping is "naive". On arithmetic, labels are "too coarse" to capture known structure.

Implication for B6: the transcoder set is per-layer (PLT), not cross-layer. The mwhanna Qwen3 sets are PLTs (repo names end in `-transcoders` or `-transcoders-lowl0`). The error-node problem applies to them too. The kill criterion must therefore be run on the error-node share of attribution, not only on feature sets.

## (4) Compute for attribution graphs at 8B-14B on one A40 or A100

- F gives no time per graph. Config: `--max_feature_nodes` default 7500; `--batch_size` default 256 (backward passes); `--dtype` options fp32, fp16, bf16; `--offload` cpu/disk/None. "More GPU RAM will allow you to do less offloading, and to use a larger batch size." Colab's 15 GB GPUs are described as enough only for Gemma-2 2B.
- D is the only timing number found: about 20 minutes on one H100 for a simple image-text QA graph on Gemma-3-4B (Section 4.2). It is for a VLM and a different model, so it is not a direct estimate. D also reports 20 H100-hours for feature analysis on one graph of about 1,000 features (Section 4.3), which is analysis, not graph construction.
- C reports API cost per graph, not GPU time (not relevant to local runs).
- **Estimate, not sourced:** weights for Qwen3-14B in bf16 are about 28 GB. That fits on an A40 (48 GB) or A100 80 GB with the transcoders stored separately, but may need offloading on an A100 40 GB. The 8B model (about 16 GB bf16) fits on either. The batch-256 backward pass will likely need offloading or a smaller batch on the A40. A single graph is plausibly minutes to tens of minutes per prompt at 8B-14B, but this must be measured. The 0.6B model is trivial.

## Novelty estimate: "verdict circuits across scale in a code reviewer"

- **Scale-across-Qwen3 with transcoder circuits and a binary forced choice: already published (B, April 2026).** Not novel as a design.
- **Verdict or judgement circuits (APPROVE/REJECT, code review): no hit found in search.** Probably open, but the search was not exhaustive (only 10 queries; no arXiv listing crawl).
- **Code review as the domain: not found.** A code-review verdict is a more useful and realistic task than planning a/an.
- Overall: **low-to-medium novelty**. The defensible contribution is the verdict task and the faithfulness controls (error-node share, random-feature nulls), not the scale design. B6 should cite B as the precedent. The P(paper) of 0.15 in BETS.md looks high given B; a more honest figure would be lower unless the verdict results are clearly different from planning.

## Proposed cheapest decisive first experiment

Run on **Qwen3-0.6B and Qwen3-4B first** (the cheapest pair with public PLTs), before 8B or 14B.

1. Build about 40 code-review prompts, balanced for APPROVE and REJECT. Use fixed templates with the verdict token as the forced next token (logit difference LD = logit(APPROVE) - logit(REJECT)). Use the existing v4 prompts only if they are verdict-format and have a clear APPROVE/REJECT token.
2. For each prompt, run circuit-tracer with the mwhanna PLTs. Record top-k features by attribution to LD (k = 10, 20), and the share of attribution carried by error nodes.
3. Decisive test: ablate the top-k features (mean or zero ablation). Compare the drop in LD to a size-matched null of random active features, with about 200 draws per prompt. Use a paired test across prompts.
4. Report the error-node share alongside.

**Kill criterion (from BETS.md, made concrete):** kill B6 if, on the 0.6B and 4B pair, top-k feature ablation does not beat the random-feature null at p < 0.05 (paired, corrected across the two models), OR if error nodes carry more than half of the attribution to LD on most prompts (the circuit is then mostly unexplained). Either outcome stops the bet at this scale.

**Cost (estimate):** about 1-2 GPU-hours on an A40 for 0.6B and 4B, including setup. Measure the time per graph before extending to 8B and 14B; the 8B-14B step is only worth doing if the 0.6B-4B result passes.

## Open items

- Read B's circuit-method section, abstract (verbatim) and limitations in full, possibly from the PDF.
- Read E (circuit-tracer paper) for its reported runtime and any error-node analysis.
- Confirm the "quarter of prompts" claim in A's full text.
- Check that the mwhanna 14B repo's file layout matches the PLT format (only the lowl0 repo was seen in the collection).
- Gemma Scope 2 technical report: none found on arXiv; only the blog (H) was read.
