"""Protocol evaluation of the multi-task model vs original multilingual and round 2. Usage: scripts/eval/eval_mt.py <weights>"""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, sys, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from lab import load, logits, metrics, ece_score
from tasks import QUESTIONS, EVENT_LABELS, move_state
from datasets import load_dataset
W = sys.argv[1]; META = json.load(open("mt_meta.json"))["temperature"]
V = json.load(open("datasets/fin_v2.json")); T = json.load(open("data/mt_test.json")); CAL = json.load(open("kaggle/pkg_mt/mt_data.json"))["cal"]
IT = json.load(open("datasets/it_test.json")); idx = json.load(open("datasets/it_idx.json"))
sst = [(x["sentence"], x["label"]) for x in load_dataset("stanfordnlp/sst2")["validation"]]
SETS = {"sent_tweet": ("sentiment", V["test_twitter"]), "sent_news_en": ("sentiment", V["test_fpb_en"]),
        "sent_news_de": ("sentiment", V["test_fpb_de"]), "sent_it": ("sentiment", [(IT[str(i)], V["test_twitter"][i][1]) for i in idx]),
        "sst2": ("sst2", sst), "agnews": ("agnews", [(r["state"], r["y"]) for r in T["agnews"]]),
        "move": ("move", [(r["state"], r["y"]) for r in T["move"]]), "event": ("event", [(r["state"], r["y"]) for r in T["event"]])}
MODELS = {"ML original": (None, {}), "ML round2": ("laya-fin-ml-v2.safetensors", {"sentiment": json.load(open("results/laya-fin-ml-v2-T.json"))["T"]}),
          "MULTI-TASK": (W, META)}
res = {}
for name, (w, temps) in MODELS.items():
    cfg, tok, m = load("laya/multilingual", w); m.eval(); res[name] = {}
    for s, (task, data) in SETS.items():
        if name != "MULTI-TASK" and task in ("move", "event"): continue
        q = QUESTIONS[task]; k = len(q["crit"])
        lg = logits(m, tok, cfg, [x for x, _ in data], q)[:, :k]; y = np.array([y for _, y in data])
        p = torch.softmax(lg / temps.get(task, 1.0), -1).numpy(); res[name][s] = (p, y)
    if name == "MULTI-TASK":   # cal predictions for per-task abstain thresholds
        calp = {}
        for task in ("sentiment", "move", "event"):
            rs = [r for r in CAL if r["task"] == task]; q = QUESTIONS[task]; k = len(q["crit"])
            lg = logits(m, tok, cfg, [r["state"] for r in rs], q)[:, :k]
            calp[task] = (torch.softmax(lg / META[task], -1).numpy(), np.array([r["y"] for r in rs]))
    del m; torch.mps.empty_cache(); print("evaluated", name, flush=True)
acc = lambda p, y: (p.argmax(1) == y).mean()
f1 = lambda p, y: np.mean([2 * ((p.argmax(1) == c) & (y == c)).sum() / max(1, (p.argmax(1) == c).sum() + (y == c).sum()) for c in range(p.shape[1])])
print("\n== accuracy (macro-F1) per test")
for s in SETS:
    print(f"{s:14s}", " | ".join(f"{n}: {acc(*res[n][s]):.3f} ({f1(*res[n][s]):.3f})" if s in res[n] else f"{n}: -" for n in MODELS))
p, y = res["MULTI-TASK"]["move"]
print("\n== move (test 2025-26): when it says LARGE, how often it really is  [TF-IDF: 50% @0.5 n=1240, 59% @0.6 n=663, 67% @0.7 n=321; base 31%]")
for q in (0.5, 0.6, 0.7, 0.8):
    sel = p[:, 2] >= q; print(f"   P(large)>={q}: {sel.sum():5d} news items, actually large {(y[sel]==2).mean() if sel.sum() else float('nan'):.0%}")
print("   move ECE:", round(ece_score(p.max(1), (p.argmax(1) == y).astype(float)), 3))
p, y = res["MULTI-TASK"]["event"]
print("\n== event type (test = agreement with the rules): acc", round(acc(p, y), 3), "macroF1", round(f1(p, y), 3))
print("\n== 'I don't know' (upgrade 3): threshold chosen on CAL for >=90% correct answers, then applied to TEST")
tests = {"sentiment": ["sent_tweet", "sent_news_en", "sent_news_de"], "move": ["move"], "event": ["event"]}
for task, (pc, yc) in calp.items():
    conf = pc.max(1); ok = pc.argmax(1) == yc; th = None
    for t in np.linspace(0.3, 0.99, 70):
        if (conf >= t).sum() >= 30 and ok[conf >= t].mean() >= 0.90: th = t; break
    if th is None: print(f"   {task}: no threshold reaches 90% on cal"); continue
    for s in tests[task]:
        pt, yt = res["MULTI-TASK"][s]; sel = pt.max(1) >= th
        print(f"   {task:9s} threshold {th:.2f} -> {s:12s}: answers {sel.mean():.0%} of the cases, correct in {(pt.argmax(1)[sel]==yt[sel]).mean():.0%} (without threshold {acc(pt, yt):.0%})")
