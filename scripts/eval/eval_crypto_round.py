"""Protocol eval: multi-task (current) vs multi-task + crypto, on every test set; CryptoBERT on the same crypto test."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from lab import load, logits, ece_score
from tasks import QUESTIONS
from datasets import load_dataset
V = json.load(open("datasets/fin_v2.json")); T = json.load(open("data/mt_test.json")); C = json.load(open("data/crypto_sent.json"))
IT = json.load(open("datasets/it_test.json")); idx = json.load(open("datasets/it_idx.json"))
sst = [(x["sentence"], x["label"]) for x in load_dataset("stanfordnlp/sst2")["validation"]]
SETS = {"CRYPTO (450)": ("sentiment", C["test_cryptonews"]), "sent_tweet": ("sentiment", V["test_twitter"]), "sent_news_en": ("sentiment", V["test_fpb_en"]),
        "sent_news_de": ("sentiment", V["test_fpb_de"]), "sent_it": ("sentiment", [(IT[str(i)], V["test_twitter"][i][1]) for i in idx]),
        "sst2": ("sst2", sst), "agnews": ("agnews", [(r["state"], r["y"]) for r in T["agnews"]]),
        "move": ("move", [(r["state"], r["y"]) for r in T["move"]]), "event": ("event", [(r["state"], r["y"]) for r in T["event"]])}
MODELS = {"current (multi-task)": ("laya-mt.safetensors", json.load(open("mt_meta.json"))["temperature"]),
          "NEW (+crypto)": ("kaggle_out/laya-mt-crypto-fp16.safetensors", json.load(open("kaggle_out/mt_meta.json"))["temperature"])}
res = {}
for name, (w, temps) in MODELS.items():
    cfg, tok, m = load("laya/multilingual", w); m.eval(); res[name] = {}
    for s, (task, data) in SETS.items():
        k = len(QUESTIONS[task]["crit"]); lg = logits(m, tok, cfg, [x for x, _ in data], QUESTIONS[task])[:, :k]
        res[name][s] = (torch.softmax(lg / temps[task], -1).numpy(), np.array([y for _, y in data]))
    del m; torch.mps.empty_cache(); print("evaluated", name, flush=True)
f1 = lambda p, y: np.mean([2 * ((p.argmax(1) == c) & (y == c)).sum() / max(1, (p.argmax(1) == c).sum() + (y == c).sum()) for c in range(p.shape[1])])
print("\naccuracy (macro-F1) per test")
for s in SETS: print(f"{s:14s}", " | ".join(f"{n}: {(res[n][s][0].argmax(1)==res[n][s][1]).mean():.3f} ({f1(*res[n][s]):.3f})" for n in MODELS))
p, y = res["NEW (+crypto)"]["move"]
print("move NEW: P(large)>=0.5 ->", int((p[:, 2] >= .5).sum()), "news items, actually large", f"{(y[p[:, 2] >= .5]==2).mean():.0%}", "(current: 554, 67%)")
p, y = res["NEW (+crypto)"]["CRYPTO (450)"]; print("crypto NEW: ECE", round(ece_score(p.max(1), (p.argmax(1) == y).astype(float)), 3), "| neutral->signal", round(((y == 2) & (p.argmax(1) != 2)).sum() / (y == 2).sum(), 2))
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tk = AutoTokenizer.from_pretrained("ElKulako/cryptobert"); cb = AutoModelForSequenceClassification.from_pretrained("ElKulako/cryptobert").eval()
L = {"bearish": 0, "bullish": 1, "neutral": 2}; id2 = {int(k): v.lower() for k, v in cb.config.id2label.items()}; X = [x for x, _ in C["test_cryptonews"]]; pred = []
with torch.no_grad():
    for i in range(0, len(X), 32):
        b = tk(X[i:i+32], padding=True, truncation=True, max_length=128, return_tensors="pt"); pred += [L[id2[int(k)]] for k in cb(**b).logits.argmax(-1)]
pred = np.array(pred); yc = np.array([y for _, y in C["test_cryptonews"]])
print(f"CryptoBERT on the same crypto test: {(pred==yc).mean():.3f} ({np.mean([2*((pred==c)&(yc==c)).sum()/max(1,(pred==c).sum()+(yc==c).sum()) for c in range(3)]):.3f})")
