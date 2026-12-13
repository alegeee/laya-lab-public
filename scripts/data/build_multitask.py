"""Multi-task dataset for Kaggle: ONLY train + cal splits are written to the upload package (tests stay local)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, random, collections, datetime as dt
from datasets import load_dataset
from event_rules import event_label
from tasks import move_state
rng = random.Random(0); CUT = "2025-01-01"; CAL_FROM = "2024-07-01"
V = json.load(open("datasets/fin_v2.json")); out = {"train": [], "cal": []}; test = {}
add = lambda split, task, state, y: out[split].append({"task": task, "state": state, "y": y})
for s, y in V["ml_train"]: add("train", "sentiment", s, y)
for s, y in V["ml_cal"]: add("cal", "sentiment", s, y)
M = json.load(open("data/moves_offhours.json")); test["move"] = []
for r in M:
    st = move_state(r["sym"], r["t"], r["text"])
    if r["split"] == "test": test["move"].append({"state": st, "y": r["y"], "event": r["event"], "sym": r["sym"], "t": r["t"]})
    else: add(r["split"], "move", st, r["y"])
from tasks import EVENT_LABELS
N = json.load(open("data/news_raw.json")); seen, ev = set(), collections.defaultdict(list)
for n in N:
    h = n["headline"].strip(); key = h.lower()
    if key in seen or not h: continue
    seen.add(key); lab = event_label(h)
    if lab is None: continue
    split = "test" if n["t"] >= CUT else "cal" if n["t"] >= CAL_FROM else "train"
    ev[split].append((h, EVENT_LABELS.index(lab)))
OTHER = EVENT_LABELS.index("other")
for split in ("train", "cal", "test"):
    evs = [x for x in ev[split] if x[1] != OTHER]; oth = [x for x in ev[split] if x[1] == OTHER]
    rng.shuffle(oth); keep = evs + oth[:int(len(evs) * 0.6)]      # cap 'other' so rare events are not drowned
    if split == "test": test["event"] = [{"state": h, "y": y} for h, y in keep]
    else:
        for h, y in keep: add(split, "event", h, y)
sst = load_dataset("stanfordnlp/sst2")["train"].shuffle(seed=0).select(range(2400))
for i, x in enumerate(sst): add("cal" if i >= 2000 else "train", "sst2", x["sentence"], x["label"])
ag = load_dataset("fancyzhx/ag_news")
agtr = ag["train"].shuffle(seed=0).select(range(1800))
for i, x in enumerate(agtr): add("cal" if i >= 1500 else "train", "agnews", x["text"], x["label"])
test["agnews"] = [{"state": x["text"], "y": x["label"]} for x in ag["test"].shuffle(seed=0).select(range(1000))]
for s in out: rng.shuffle(out[s])
json.dump(out, open("kaggle/pkg_mt/mt_data.json", "w")); json.dump(test, open("data/mt_test.json", "w"))
for s in out: print(s, dict(collections.Counter(r["task"] for r in out[s])))
print("local tests:", {k: len(v) for k, v in test.items()})
