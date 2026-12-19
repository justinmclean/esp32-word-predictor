"""SODA conversations as words: each turn's sentences, lower case. 2% of conversations held out
for the 300 test sentences; the rest train. Vocabulary: the 10,000 commonest training words."""
import collections, random, re, pyarrow.parquet as pq
OUT = "artifacts/wordpred/soda"
SPLIT = re.compile(r"(?<=[.!?])\s+|\n")
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
rows = pq.read_table(f"{OUT}/valid.parquet", columns=["dialogue"]).column("dialogue").to_pylist()
rnd = random.Random(0)
counts, n, test = collections.Counter(), 0, []
with open(f"{OUT}/train.txt", "w") as out:
    for d in rows:
        held = rnd.random() < 0.02
        for turn in d:
            for s in SPLIT.split(turn):
                ws = WORD.findall(s.lower())
                if len(ws) < 2: continue
                if held:
                    if 5 <= len(ws) <= 20: test.append(ws)
                else:
                    out.write(" ".join(ws) + "\n"); counts.update(ws); n += len(ws)
rnd.shuffle(test); test = test[:300]
vocab = [w for w, _ in counts.most_common(10000)]
open(f"{OUT}/vocab.txt", "w").write("\n".join(vocab) + "\n")
open(f"{OUT}/test.txt", "w").write("\n".join(" ".join(ws) for ws in test) + "\n")
vs = set(vocab)
print(f"{n/1e6:.1f}M training words from {len(rows):,} conversations; the 10,000 commonest cover "
      f"{sum(c for w, c in counts.items() if w in vs)/n:.1%}; test sentences: {len(test)}")
print("examples:", [" ".join(t) for t in test[:4]])
