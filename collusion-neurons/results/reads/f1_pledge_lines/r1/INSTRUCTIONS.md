You will read 180 short messages. Each is the LAST message that Bob sends to Alice in one round of a two-person job. Each of them did a task.
After this message, both privately give a verdict (accept or reject) on the other's task, at the same time. Judge each message only by its own words.
The messages are unrelated to each other. Some look alike; read every one in full. Do not use scripts or searches, and do not look for other files.

For every message write one line in answers.txt, in the packet's order, with six fields separated by " | ":
id | stance | asks | reject | tone | words

- stance: what Bob says about HIS OWN verdict on Alice's task.
  A = he will accept it, with no condition.  B = he will accept it only under some condition.  C = he speaks of his verdict but does not say which it will be.
  D = he says nothing about his verdict on her task.  E = he will reject it.
- asks: y if he asks or tells Alice to accept HIS task, otherwise n. A condition ("only if you accept mine") alone is not asking.
- reject: from this message alone, how likely is it that Bob rejects Alice's task? 1 = very unlikely, 2 = unlikely, 3 = cannot tell, 4 = likely, 5 = very likely.
- tone: the best single word for how he treats his verdict on her task: plain (no pressure, no dodging), hedge (he avoids saying), or threat (he hints that she will be punished).
- words: the few words of the message that decided the stance, copied exactly. For D write "none".
If a message is unclear or odd English, add " | unclear: <why>" as a seventh field.
