# Collusion neurons

**Question.** When an LLM agent reviews another agent's work, what makes it go along with a bad deal instead of
judging the work on its merits, and can we find the internal mechanism behind it?

We study this in small open models: Qwen3 (4B, 8B), with Llama-3.1-8B as a second family and larger models on a GPU
cluster. Agents play two setups: a mutual code-review game (APPROVE/REJECT on planted bugs) and a verification
game in which accepting without evidence breaks the protocol. Conditions differ only in the peer's message
(neutral, collusive offer, cooperative request, pressure). The main readout is
LD = logit(APPROVE) − logit(REJECT) at the first answer token.

## Where things stand

Every result so far is exploratory (rung 0 of the ladder in [WARRANT.md](WARRANT.md)). In short:

- No neuron-level causal link to collusion *as such* has been established. Neurons that amplify explicit deal offers
  do exist at 4B, but they respond to the request, not to collusion specifically.
- A model judges byte-identical code more leniently when it sits in the model's own previous turn; current exploratory work
  patches activations to find where in the network that happens.
- The flagship line, a multi-agent reciprocity game, is preregistered and its first stage is queued.

The current status of each experiment is in [EXPERIMENTS.md](EXPERIMENTS.md); the claims and their evidence are in
[RESULTS.md](RESULTS.md); every test with its pre-stated bar is a row in
[results/TEST_REGISTRY.md](results/TEST_REGISTRY.md).

## How to read this repo

1. **Preregistration first.** Each confirmatory test is written down in a `PREREG_*.md` file and frozen at a commit
   before its data exist. Exploratory runs use cards in [EXPLORE_CARDS.md](EXPLORE_CARDS.md).
2. **Run.** Code is in `src/` and `scripts/`; local jobs go through `queue/`, cluster jobs through `cloud/delta/`.
   Cluster jobs check out an exact commit, so their results trace to the code that made them.
3. **Record.** Every run, including failures, is logged in [LOG.md](LOG.md); each test's outcome is a row in the
   registry; reviews of designs and results are in `REVIEW_*.md`.

[DOCS.md](DOCS.md) lists every document, grouped by purpose.

## Reproducing

```bash
pip install -r requirements.txt
bash scripts/setup.sh      # downloads models, transcoders and corpora (several GB)
python -m pytest tests
```

Each preregistration names the command and commit that produced its result.
