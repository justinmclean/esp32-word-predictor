"""SODA conversations with Australian names and places. The word list: SODA's, with the 500 most
common NSW names and 44 Australian places in the slots of the rarest SODA-only names. In half
the lines that use a person's name, SODA's names become NSW names, drawn by how common they are,
so the model learns them in the same places. Plus the .au web sentences naming a place.
Writes vocab.txt, train.txt, test.txt and names.txt (the names, shown on the board only after
two letters; "!" marks a word never shown)."""
import re, os, csv, shutil, random, pyarrow.parquet as pq
from collections import Counter
A = ""   # run from the repo root, with the data under artifacts/
HERE = os.path.dirname(os.path.abspath(__file__))
SRC, D = A + "artifacts/wordpred/soda/", A + "artifacts/wordpred/soda_names/"
os.makedirs(D, exist_ok=True)
random.seed(0)
PLACES = """melbourne brisbane perth hobart darwin canberra geelong newcastle wollongong cairns townsville
ballarat bendigo toowoomba launceston mackay rockhampton bundaberg albury wagga mildura shepparton dubbo
tamworth bathurst broome kalgoorlie geraldton bunbury mandurah fremantle devonport burnie parramatta penrith
ipswich frankston bondi byron uluru queensland tasmania victoria wales springs sydney adelaide australia
hamilton zealand auckland bali fiji singapore bangkok vegas uk usa""".split()
UNHIDE = {"adelaide", "holden", "byron", "hamilton"}
NEVER = {"notnamed"}
births = Counter()
for r in csv.DictReader(open(A + "artifacts/names_nsw/popular-baby-names-1952-to-2024.csv", encoding="utf-8-sig")):
    births[r["Name"].strip().lower()] += int(r["Number"])
nsw = [n for n, _ in births.most_common()]
top500, top800 = nsw[:500], set(nsw[:800])
vocab = [w.strip() for w in open(SRC + "vocab.txt")]
inv = set(vocab)
soda_names = {l.strip() for l in open(os.path.join(HERE, "hide_names.txt"))
              if l.strip() and not l.startswith("#")} | {"adelaide", "holden"}   # the list as first made
soda_names -= UNHIDE
add = [p for p in PLACES if p not in inv] + [n for n in top500 if n not in inv and n not in PLACES]
slots = [i for i in range(len(vocab) - 1, -1, -1)
         if vocab[i] in soda_names and vocab[i] not in top800 and vocab[i] not in NEVER][:len(add)]
assert len(slots) == len(add)
dropped = {vocab[i] for i in slots}
for i, w in zip(slots, add): vocab[i] = w
open(D + "vocab.txt", "w").write("\n".join(vocab) + "\n")
vs = set(vocab)
names = sorted((soda_names - dropped - NEVER - set(PLACES)) | {n for n in top500 if n in vs and n not in inv} |
               {n for n in top500 if n in soda_names and n in vs})
open(D + "names.txt", "w").write("".join(f"!{w}\n" for w in sorted(NEVER)) + "\n".join(names) + "\n")
print(f"added {len(add)} ({len(add) - sum(p in add for p in PLACES)} names), dropped {len(dropped)} SODA names; "
      f"{len(names)} names shown after two letters")
shutil.copy(SRC + "test.txt", D + "test.txt")
# NSW names to draw from: the top 500 that are in the list as names, weighted by births
pool = [n for n in top500 if n in names]
weights = [births[n] for n in pool]
swap_from = soda_names & vs | dropped                # SODA names, kept or dropped
soda = open(SRC + "train.txt").read().splitlines()
c_sw = 0
for k in range(6000, len(soda)):                     # the held-out start stays as it is
    ws = soda[k].split()
    if any(w in swap_from for w in ws) and random.random() < 0.5:
        m = {}
        for j, w in enumerate(ws):
            if w in swap_from:
                if w not in m: m[w] = random.choices(pool, weights)[0]
                ws[j] = m[w]; c_sw += 1
        soda[k] = " ".join(ws)
print("swapped", c_sw, "name uses")
SPLIT = re.compile(r"(?<=[.!?])\s+|\n"); WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
back = {}
for l in open(os.path.join(HERE, "..", "tools", "au_spelling.txt")):
    if l.strip() and not l.startswith("#"):
        a, b = l.split(); back[b] = a
ps = set(PLACES) - {"springs", "wales", "victoria", "australia", "sydney", "hamilton"}
t = pq.read_table(A + "artifacts/fineweb/000_00000.parquet", columns=["url", "text"])
sents, seen = [], set()
for u, x in zip(t.column("url").to_pylist(), t.column("text").to_pylist()):
    if not re.match(r"https?://[^/]*\.au(/|:|$)", u): continue
    for s in SPLIT.split(x):
        ws = [back.get(w, w) for w in WORD.findall(s.lower())]
        if 4 <= len(ws) <= 40 and ps & set(ws):
            j = " ".join(ws)
            if j not in seen: seen.add(j); sents.append(j)
print(len(sents), ".au place sentences")
head, rest = soda[:6000], soda[6000:] + sents
random.shuffle(rest)
open(D + "train.txt", "w").write("\n".join(head + rest) + "\n")
cnt = Counter(w for l in rest for w in l.split() if w in set(top500[:40]))
print("top NSW names in training:", " ".join(f"{n}:{cnt[n]}" for n in top500[:40]))
