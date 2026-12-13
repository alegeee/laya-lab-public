"""laya-sec v1 data: download (verified hashes) -> prepare -> drop near duplicates -> split 80/10/10 -> Kaggle package (train+cal only, tests stay local).
Replay: SST-2 and AG News, the same samples as build_multitask.py, about 20% of the training records."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import collections, json, random
from datasets import load_dataset
import sec_data as sd
recs = sd.load_sms(sd.fetch("sms")) + sd.load_email(sd.fetch("email"))
recs = [dict(r, text=sd.prepare(r["text"])) for r in recs]; recs = [r for r in recs if r["text"]]
kept, removed = sd.dedup(recs); parts = sd.split(kept)
# dedup statistics (single-linkage chaining check)
g = sd.dup_groups([r["text"] for r in recs]); members = collections.defaultdict(list)
for i, k in enumerate(g): members[k].append(i)
multi = [v for v in members.values() if len(v) > 1]
conflict_removed = sum(len(v) for v in multi if len({recs[i]["y"] for i in v}) > 1)
dedup_stats = {"groups_gt1": len(multi), "largest_group": max((len(v) for v in multi), default=1),
               "top5_group_sizes": sorted((len(v) for v in multi), reverse=True)[:5],
               "removed_conflict": conflict_removed, "removed_plain": removed - conflict_removed}
for k, v in parts.items(): json.dump(v, open(sd.SEC_DIR / f"{k}.json", "w"), ensure_ascii=False)
out = {"train": [{"task": "message", "state": r["text"], "y": r["y"]} for r in parts["train"]],
       "cal": [{"task": "message", "state": r["text"], "y": r["y"]} for r in parts["cal"]]}
sst = load_dataset("stanfordnlp/sst2")["train"].shuffle(seed=0).select(range(2400))
for i, x in enumerate(sst): out["cal" if i >= 2000 else "train"].append({"task": "sst2", "state": x["sentence"], "y": x["label"]})
ag = load_dataset("fancyzhx/ag_news")["train"].shuffle(seed=0).select(range(1800))
for i, x in enumerate(ag): out["cal" if i >= 1500 else "train"].append({"task": "agnews", "state": x["text"], "y": x["label"]})
rng = random.Random(0)
for s in out: rng.shuffle(out[s])
pkg = _R / "kaggle" / "pkg_sec"; pkg.mkdir(parents=True, exist_ok=True); json.dump(out, open(pkg / "mt_data.json", "w"), ensure_ascii=False)
rep = {"raw": len(recs), "removed_duplicates": removed, "dedup_stats": dedup_stats,
       "splits": {k: dict(collections.Counter(f"{r['source']}:{r['y']}" for r in v)) for k, v in parts.items()},
       "package": {s: dict(collections.Counter(r["task"] for r in out[s])) for s in out},
       "hashes": {n: s["sha256"] for n, s in sd.SOURCES.items()}}
json.dump(rep, open(sd.SEC_DIR / "build_report.json", "w"), indent=2); print(json.dumps(rep, indent=2))
