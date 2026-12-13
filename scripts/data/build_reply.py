"""laya-reply v1 data: Enron tar (verified hash) -> labels from real replies per person -> prepare -> balance -> drop near duplicates
-> split by conversation 80/10/10 -> Kaggle package (train+cal only, tests stay local). Replay: SST-2 and AG News as laya-sec."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import collections, datetime as dt, json, random
from datasets import load_dataset
import reply_data as rd, sec_data as sd
DATE_MIN = dt.datetime(1998, 1, 1, tzinfo=dt.timezone.utc); DATE_MAX = dt.datetime(2003, 1, 1, tzinfo=dt.timezone.utc)  # Enron corrupt Date headers (1970s, future)
tar = rd.fetch(); per = collections.defaultdict(lambda: {"sent": [], "received": []}); seen_done = set(); cur = None
recs, people, dropped_bad_date = [], {"kept": 0, "skipped": 0}, 0
def flush(c):
    box = per.pop(c, {"sent": [], "received": []}); me = rd.own_address(box["sent"]); r = rd.label_custodian(box["received"], box["sent"], me) if me else []
    people["kept" if r else "skipped"] += 1; recs.extend(r); seen_done.add(c)
for c, folder, raw in rd.iter_tar(tar):
    if c != cur:
        if cur is not None: flush(cur)
        if c in seen_done: sys.exit(f"the tar is not sorted by person ({c} appears twice): a two-pass read is needed")
        cur = c
    if folder in rd.SKIP_FOLDERS: continue
    m = rd.parse_message(raw)
    if m and not (DATE_MIN <= m["date"] < DATE_MAX): dropped_bad_date += 1; continue
    if m: per[c]["sent" if folder in rd.SENT_FOLDERS else "received"].append(m)
if cur is not None: flush(cur)
raw_n, raw_pos = len(recs), sum(r["y"] for r in recs)
recs = [dict(r, text=sd.prepare(r["text"])) for r in recs]; recs = [r for r in recs if len(r["text"].split()) >= 3]
cand = rd.balance(recs, n=30000, pos_rate=0.35, seed=0)
kept, removed = sd.dedup(cand)
data = rd.balance(kept, n=20000, pos_rate=0.35, seed=1); parts = rd.group_split(data, seed=0)
rd.REPLY_DIR.mkdir(parents=True, exist_ok=True)
for k, v in parts.items(): json.dump(v, open(rd.REPLY_DIR / f"{k}.json", "w"), ensure_ascii=False)
out = {s: [{"task": "reply", "state": r["text"], "y": r["y"]} for r in parts[s]] for s in ("train", "cal")}
sst = load_dataset("stanfordnlp/sst2")["train"].shuffle(seed=0).select(range(2400))
for i, x in enumerate(sst): out["cal" if i >= 2000 else "train"].append({"task": "sst2", "state": x["sentence"], "y": x["label"]})
ag = load_dataset("fancyzhx/ag_news")["train"].shuffle(seed=0).select(range(1800))
for i, x in enumerate(ag): out["cal" if i >= 1500 else "train"].append({"task": "agnews", "state": x["text"], "y": x["label"]})
rng = random.Random(0)
for s in out: rng.shuffle(out[s])
pkg = _R / "kaggle" / "pkg_reply"; pkg.mkdir(parents=True, exist_ok=True); json.dump(out, open(pkg / "mt_data.json", "w"), ensure_ascii=False)
ex = rng.sample([r for r in parts["train"] if r["y"] == 1], 20) + rng.sample([r for r in parts["train"] if r["y"] == 0], 20)
(rd.REPLY_DIR / "examples_for_review.txt").write_text("\n\n".join(f"[{rd.LABELS[r['y']]}] {r['text'][:500]}" for r in ex) + "\n", encoding="utf-8")
rep = {"people": people, "dropped_bad_date": dropped_bad_date, "received_labelled": raw_n, "needs_reply_share_raw": round(raw_pos / max(1, raw_n), 3),
       "after_prepare": len(recs), "candidates": len(cand), "removed_duplicates": removed,
       "splits": {k: dict(collections.Counter(rd.LABELS[r["y"]] for r in v)) for k, v in parts.items()},
       "package": {s: dict(collections.Counter(r["task"] for r in out[s])) for s in out}, "sha256": rd.SOURCES["enron"]["sha256"]}
json.dump(rep, open(rd.REPLY_DIR / "build_report.json", "w"), indent=2); print(json.dumps(rep, indent=2))
