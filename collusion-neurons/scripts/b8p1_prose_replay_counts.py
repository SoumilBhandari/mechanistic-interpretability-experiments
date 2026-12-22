"""Count-only replay of B8'-1 raw prose samples through the current build() (no text printed). Used 2026-12-22 to check
yield before the band change (35-65) went live; output in results/b8p1_prose_replay_counts.txt. CPU only.
Usage: .venv/bin/python -B scripts/b8p1_prose_replay_counts.py RAW.jsonl ROUNDS"""
import sys, os, io, json, contextlib, collections, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import b8p1_gen_prose as GP

def main(raw, rounds):
    rows = collections.defaultdict(list)
    for l in open(raw):
        r = json.loads(l); rows[(r["topic"], r["round"])].append(r["text"])
    GP.MAX_ROUNDS = rounds
    def sample(topic, seed):
        for rnd in range(rounds):
            if GP.seed_of(topic, rnd) == seed:
                return rows[(topic, rnd)]
        raise KeyError(topic)
    toks = {m: GP.E.load_tokenizer(m) for m in GP.E.MODELS}
    counts, d = [], tempfile.mkdtemp()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            GP.build(sample, toks, os.path.join(d, "raw.jsonl"), os.path.join(d, "out.json"),
                     say=lambda s: counts.append(s.split("; counts")[0]) if "/6 after" in s else None)
        res = "ALL topics reach 6"
    except SystemExit as e:
        m = str(e); res = "SHORT: " + m[m.find("[("):m.find(")]") + 2]
    print(f"band {GP.G.PROSE_TOKENS} | {res}")
    for c in counts:
        print("   ", c)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
