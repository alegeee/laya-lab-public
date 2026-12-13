import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, re, collections
D = json.load(open("datasets/fin_sent.json")); tr = D["train"] + D["cal"]
def norm(t):
    t = re.sub(r"https?://\S+", " ", t.lower()); t = re.sub(r"\$[a-z]+", " ", t); t = re.sub(r"[0-9.,%]+", " 0 ", t)
    return frozenset(re.findall(r"[a-z]+|0", t))
TR = [norm(t) for t, _ in tr]
inv = collections.defaultdict(list)
for i, s in enumerate(TR):
    for w in s: inv[w].append(i)
df = {w: len(v) for w, v in inv.items()}
exact, near = [], []
trset = {}
for i, s in enumerate(TR): trset.setdefault(s, i)
for j, (t, y) in enumerate(D["test"]):
    s = norm(t)
    if not s: continue
    if s in trset: exact.append(j); continue
    rare = sorted(s, key=lambda w: df.get(w, 0))[:3]
    cand = set(i for w in rare for i in inv.get(w, []))
    best = max((len(s & TR[i]) / len(s | TR[i]) for i in cand), default=0)
    if best >= 0.8: near.append(j)
json.dump({"exact": exact, "near": near}, open("datasets/leak_idx.json", "w"))
print(f"test={len(D['test'])} exact duplicates (normalized)={len(exact)} near duplicates (Jaccard>=0.8)={len(near)}")
for j in (exact + near)[:6]: print("  es:", D["test"][j][0][:100])
