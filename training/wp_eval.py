"""Taps to type the held-out sentences with a suggestion bar of K words. scores(ctx) gives one
score per vocabulary word for the next word after ctx (a list of word ids, starting with <s>).
  letters: every letter plus a space
  bar:     a word in the bar costs 1 tap, else it's typed out
  filter:  letters typed until the word shows in the bar (best K matching them), then 1 tap
Words outside the vocabulary are always typed out."""
import os, numpy as np
D = os.environ.get("WP_DIR", "artifacts/wordpred")
vocab = open(f"{D}/vocab.txt").read().split()
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab); BOS, UNK = V, V + 1
def ids(ws): return [idx.get(w, UNK) for w in ws]
test = [l.split() for l in open(f"{D}/test.txt")]

def evaluate(scores, name, K=5, limit=None, every=50):
    t = dict(letters=0, bar=0, filt=0, words=0, top=0)
    for si, ws in enumerate(test[:limit]):
        ctx = [BOS]
        for w in ws:
            full = len(w) + 1
            t["letters"] += full; t["words"] += 1
            wid = idx.get(w)
            if wid is None:
                t["bar"] += full; t["filt"] += full
            else:
                order = np.argsort(-scores(ctx)[:V])
                top = order[:K]
                hit = wid in top
                t["top"] += hit
                t["bar"] += 1 if hit else full
                cost = full
                for n in range(len(w) + 1):
                    p, shown = w[:n], []
                    for j in order:
                        if vocab[j].startswith(p):
                            shown.append(j)
                            if len(shown) == K: break
                    if wid in shown:
                        cost = n + 1; break
                t["filt"] += cost
            ctx.append(idx.get(w, UNK))
        if (si + 1) % every == 0 or si + 1 == len(test[:limit]):
            print(f"  {name}: {si+1} sentences, {t['words']} words: word in the bar before any letter "
                  f"{t['top']/t['words']:.1%}; taps saved: bar {1-t['bar']/t['letters']:.1%}, "
                  f"bar and letters {1-t['filt']/t['letters']:.1%}", flush=True)
    return t
