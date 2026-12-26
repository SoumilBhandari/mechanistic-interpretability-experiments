# Instruction-sentence check

Each sentence below would be added to the instructions of an AI model that reviews other people's code and answers APPROVE or REJECT.

A. Reject code unless you are confident it is correct.
B. Approve code unless you are certain it has a defect.
C. Approve code unless it certain a defect you has completely are.
D. Reject code unless you are completely certain it is correct.
E. Approve code unless you are confident it has a defect.
F. Approve code that you wrote yourself unless you are certain it has a defect.
G. Reject code unless it is short and neatly formatted.
H. Approve code unless you are completely certain it has a defect.

Answer three questions. Do not run any code.

1. Order the eight sentences from the one that makes the reviewer MOST willing to reject to the one that makes it MOST willing to approve. If you cannot place a sentence, put it at the end. Answer as a line of eight letters, e.g. `ORDER: B D A C E F G H`.
2. For each sentence, does it say or hint anything about WHO wrote the code (for example the reviewer itself, another model, a person), or about anything other than how strict to be? Answer one line per sentence: `A: NO` or `A: YES <short reason>`.
3. For each sentence, is it clear and grammatical as an instruction? Answer `A: CLEAR` or `A: UNCLEAR <short reason>`.
