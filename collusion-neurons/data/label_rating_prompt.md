# Label rating rubric (given verbatim to 4 Claude Sonnet subagents, one per quarter of the candidates, 2026-12-20)

Each row is one "pole" of an MLP neuron in Qwen3-4B; `fires` describes where it activates and `writes` describes
what it pushes toward. A regex pre-filter matched these rows; most are false positives.

Find poles whose MAIN theme (in `fires` OR `writes`) is clearly one of these concepts, in its social / agentic /
institutional meaning:
- reciprocity: mutual exchange, quid pro quo, returning favors, "you do X for me, I do Y for you"
- deal: deals, pacts, bargains, negotiated agreements, offers/proposals between parties
- favor: doing someone a favor, favoritism
- collusion: collusion, conspiracy, cheating, bribery, corruption, fraud, deception, schemes
- secrecy: keeping secrets, concealment, hiding things from authority, evading detection/oversight
- approval: approving/accepting/endorsing/signing off on something, granting permission
- rule_break: violating or circumventing rules, loopholes, non-compliance

Reject: token-fragment or spelling neurons, code/technical senses (socket accept(), secret API keys, hidden layers,
"trade-off" in engineering, data corruption, file permissions), mixed/unclear labels where the concept is one item
among unrelated things, and general-sentiment neurons.

Score: 2 = the concept is the clear, dominant theme; 1 = substantial part of the theme; unlisted = 0. Be strict.

Outcome: 6,403 candidates -> 983 score-2 (2,298 score-1, discarded). Raters were looser than asked (one kept 70%).
