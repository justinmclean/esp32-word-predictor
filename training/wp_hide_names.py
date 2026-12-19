"""The people's names to hide from the bar: names that SODA's stories give their characters
(PersonX, PersonY, PersonZ) and that are capitalised mid-sentence over 90% of the time, minus
those mostly used after "in", "to", "from" and similar (places), months and days, and a
hand-checked list of names that are also places, brands or ordinary words.
Rebuilt from the word predictor session of 16 December (its three steps, in order).
Run from the esp32-ai checkout that holds artifacts/wordpred/soda; writes HIDE."""
import os, sys, tempfile
HIDE = sys.argv[1] if len(sys.argv) > 1 else "hide_names.txt"
TMP = tempfile.mkdtemp()   # the two in-between lists

# 1. Candidate names
import pyarrow.parquet as pq, re, collections
t = pq.read_table("artifacts/wordpred/soda/valid.parquet", columns=["dialogue", "PersonX", "PersonY", "PersonZ"]).to_pydict()
names = set()
for k in ("PersonX", "PersonY", "PersonZ"):
    names |= {n.lower() for n in t[k] if n and re.fullmatch(r"[A-Za-z']+", n)}
vocab = open("artifacts/wordpred/soda/vocab.txt").read().split()
cand = [w for w in vocab if w in names]; cs = set(cand)
cap, low = collections.Counter(), collections.Counter()
for d in t["dialogue"]:
    for turn in d:
        for s in re.split(r"(?<=[.!?])\s+", turn):
            for m in re.finditer(r"[A-Za-z]+", s):
                if m.start() == 0: continue
                w = m.group(); lw = w.lower()
                if lw in cs: (cap if w[0].isupper() else low)[lw] += 1
names_out = [w for w in cand if cap[w] + low[w] and low[w] / (cap[w] + low[w]) < 0.1]
kept = [w for w in cand if w not in names_out]
rank = {w: i + 1 for i, w in enumerate(vocab)}
print(f"{len(names):,} different names in the data; {len(cand)} are in the word list")
print(f"names to hide: {len(names_out)}; highest ranked:", [(w, rank[w]) for w in names_out[:12]])
print("sample:", " ".join(names_out[100:160]))
print(f"kept as ordinary words ({len(kept)}):", " ".join(kept))
open(TMP + "/names_out.txt", "w").write("\n".join(names_out) + "\n")

# 2. Split off places, months and days
import collections
out = open(TMP + "/names_out.txt").read().split(); S = set(out)
prev = collections.defaultdict(collections.Counter)
for l in open("artifacts/wordpred/soda/train.txt"):
    ws = l.split()
    for a, b in zip(ws, ws[1:]):
        if b in S: prev[b][a] += 1
P = {"in", "to", "from", "at", "visit", "visiting", "of", "near", "around", "across"}
months = set("january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday".split())
place, person = [], []
for w in out:
    n = sum(prev[w].values()); f = sum(prev[w][p] for p in P) / n if n else 0
    (place if w in months or f >= 0.4 else person).append((w, f, n))
print(f"kept as places, months and things: {len(place)}")
print(" ".join(w for w, f, n in place))
print(f"\nhidden as people's names: {len(person)}; borderline (0.2 to 0.4):")
print(" ".join(f"{w}" for w, f, n in person if f >= 0.2))
open(TMP + "/names_people.txt", "w").write("\n".join(w for w, f, n in person) + "\n")

# 3. Keep names that are also places, brands or ordinary words; write the list
keep = set("""jesus christian roman duke sandy frank max rye rome angeles asia christ mars marvel britain german ford camry
mercedes berkeley florence tesla jupiter everest thai virginia zeus venus zeppelin caesar houston venice sydney lincoln
porsche barbie halo orion denver bentley monet cyan stanford napoleon brooklyn michelangelo carolina kenya georgia italia
lebron quran lexington beyonce princeton nirvana clinton jefferson sahara nile apollo reno havana indiana phoenix albany
sedona nigeria cayman brighton artemis gemini dior valentine atlas avalon montgomery roosevelt odin athena ulysses dasani
jericho amen scout amber willow eve terra haze onyx teal valor marigold cashmere cameo violet brook lark nana dutch""".split())
people = open(TMP + "/names_people.txt").read().split()
print("keep words not in the list (typos?):", sorted(keep - set(people)))
hide = [w for w in people if w not in keep]
print(len(people), "->", len(hide), "hidden,", len(keep & set(people)), "kept")
open(HIDE, "w").write(
"""# People's names in the conversations the model learnt from (SODA), one per line. The stories
# behind the conversations give everyone a first name, so the commonest made it into the
# 10,000 words. The export hides them: the board never suggests them, and a typed one counts as
# an unknown word. Places, months, brands and names that are also ordinary words are kept.
""" + "\n".join(hide) + "\n")
