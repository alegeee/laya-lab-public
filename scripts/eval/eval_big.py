"""Protocol eval of a candidate vs the model in use (laya-mt) on every test, with a paired McNemar test per test set.
Usage: scripts/eval/eval_big.py <candidate weights> <candidate meta>"""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, sys, math, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from lab import load, logits, ece_score
from tasks import QUESTIONS
from datasets import load_dataset
from scipy.stats import binomtest
W, META = sys.argv[1], sys.argv[2]
V = json.load(open("datasets/fin_v2.json")); T = json.load(open("data/mt_test.json")); C = json.load(open("data/crypto_sent.json"))
IT = json.load(open("datasets/it_test.json")); idx = json.load(open("datasets/it_idx.json"))
sst = [(x["sentence"], x["label"]) for x in load_dataset("stanfordnlp/sst2")["validation"]]
SETS = {"crypto": ("sentiment", C["test_cryptonews"]), "tweet": ("sentiment", V["test_twitter"]), "news_en": ("sentiment", V["test_fpb_en"]),
        "news_de": ("sentiment", V["test_fpb_de"]), "italian": ("sentiment", [(IT[str(i)], V["test_twitter"][i][1]) for i in idx]),
        "sst2": ("sst2", sst), "agnews": ("agnews", [(r["state"], r["y"]) for r in T["agnews"]]),
        "move": ("move", [(r["state"], r["y"]) for r in T["move"]]), "event": ("event", [(r["state"], r["y"]) for r in T["event"]]),
        "topic": ("topic", [(r["state"], r["y"]) for r in T["topic"]]), "official": ("official", [(r["state"], r["y"]) for r in T.get("official", [])])}
MODELS = {"in use (laya-mt)": ("laya-mt.safetensors", json.load(open("mt_meta.json"))["temperature"]), "CANDIDATE": (W, json.load(open(META))["temperature"])}
res = {}
for name, (w, temps) in MODELS.items():
    cfg, tok, m = load("laya/multilingual", w); m.eval(); res[name] = {}
    for s, (task, data) in SETS.items():
        if task not in temps: continue
        k = len(QUESTIONS[task]["crit"]); lg = logits(m, tok, cfg, [x for x, _ in data], QUESTIONS[task])[:, :k]
        res[name][s] = (torch.softmax(lg / temps[task], -1).numpy(), np.array([y for _, y in data]))
    del m; torch.mps.empty_cache(); print("evaluated", name, flush=True)
f1 = lambda p, y: np.mean([2 * ((p.argmax(1) == c) & (y == c)).sum() / max(1, (p.argmax(1) == c).sum() + (y == c).sum()) for c in range(p.shape[1])])
A, B = MODELS; print(f"\n{'test':9s} {'n':>5s} | {'in use':>8s} | {'candidate':>9s} | diff   | McNemar p | verdict")
verdicts = {}
for s in SETS:
    if s not in res[B]: continue
    pb, y = res[B][s]; cb = pb.argmax(1) == y; accb = cb.mean()
    if s in res[A]:
        ca = res[A][s][0].argmax(1) == y; b01, b10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = binomtest(b10, b01 + b10).pvalue if b01 + b10 else 1.0; d = accb - ca.mean()
        v = "BETTER" if d > 0 and p < 0.05 else "WORSE" if d < 0 and p < 0.05 else "tie (not significant)"
        print(f"{s:9s} {len(y):5d} | {ca.mean():8.3f} | {accb:9.3f} | {d:+.3f} | {p:9.3g} | {v}")
    else:
        v = "new"; print(f"{s:9s} {len(y):5d} | {'-':>8s} | {accb:9.3f} |   -    |     -     | new task (F1 {f1(pb, y):.3f})")
    verdicts[s] = v
if "move" in res[B]:
    p, y = res[B]["move"]; sel = p[:, 2] >= 0.5
    print(f"\nmove candidate: P(large)>=0.5 -> {sel.sum()} news items, actually large {(y[sel]==2).mean():.0%}  (in use: 554, 67%)")
if "crypto" in res[B]:
    p, y = res[B]["crypto"]; print(f"crypto candidate: ECE {ece_score(p.max(1), (p.argmax(1)==y).astype(float)):.3f}, neutral->signal {((y==2)&(p.argmax(1)!=2)).sum()/(y==2).sum():.2f}")
print("GATE:", "PASSED" if not any(v == "WORSE" for v in verdicts.values()) and any(v in ("BETTER", "new") for v in verdicts.values()) else "NOT PASSED", "|", {k: v for k, v in verdicts.items() if v != "tie (not significant)"})
