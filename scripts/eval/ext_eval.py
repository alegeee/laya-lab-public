import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from lab import *
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForSequenceClassification
# unify labels to our order: 0 bearish, 1 bullish, 2 neutral. PhraseBank: 0 neg, 1 neu, 2 pos
fpb_map = {0: 0, 1: 2, 2: 1}
FPB = [(x["sentence"], fpb_map[x["label"]]) for x in load_dataset("warwickai/financial_phrasebank_mirror")["train"]]
DE = [(x["sentence"], fpb_map[x["label"]]) for x in load_dataset("scherrmann/financial_phrasebank_75agree_german")["test"]]
TW = [tuple(r) for r in json.load(open("datasets/fin_sent.json"))["test"]]
TWtr = json.load(open("datasets/fin_sent.json"))["train"]
SETS = {"Twitter test (in-domain)": TW, "PhraseBank EN (new)": FPB, "PhraseBank DE (real German)": DE}
def report(name, preds_by_set):
    cells = []
    for s, (P, Y) in preds_by_set.items():
        P, Y = np.array(P), np.array(Y); acc = (P == Y).mean()
        f1 = np.mean([2*((P==k)&(Y==k)).sum()/max(1,(P==k).sum()+(Y==k).sum()) for k in range(3)])
        fa = ((Y == 2) & (P != 2)).sum() / max(1, (Y == 2).sum())
        cells.append(f"{acc:.3f}/{f1:.3f}/{fa:.2f}")
    print(f"{name:30s} " + " | ".join(cells), flush=True)
print("format: accuracy / macro-F1 / share of neutrals taken for a signal  -  columns:", " | ".join(SETS))
for name, mdir, w, T in (("Laya EN original", MODEL_DIR, None, 1.76), ("Laya EN migliorata", MODEL_DIR, "laya-fin.safetensors", 1.0),
                         ("Laya multilingual original", "laya/multilingual", None, 1.0), ("Laya multilingue migliorata", "laya/multilingual", "laya-fin-ml.safetensors", 1.0)):
    cfg, tok, m = load(mdir, w); m.eval()
    report(name, {s: (logits(m, tok, cfg, [x for x, _ in D], QUESTIONS["v1_plain"]).argmax(1).tolist(), [y for _, y in D]) for s, D in SETS.items()})
    del m; torch.mps.empty_cache()
# FinBERT (ProsusAI): labels positive/negative/neutral. NB: trained on PhraseBank -> in-domain on those columns
tk = AutoTokenizer.from_pretrained("ProsusAI/finbert"); fb = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(DEV).eval()
lab2ours = {"negative": 0, "positive": 1, "neutral": 2}; id2 = fb.config.id2label
def fb_pred(X):
    out = []
    for i in range(0, len(X), 64):
        b = tk(X[i:i+64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
        with torch.no_grad(): out += [lab2ours[id2[int(k)]] for k in fb(**b).logits.argmax(-1).cpu()]
    return out
report("FinBERT (ProsusAI)*", {s: (fb_pred([x for x, _ in D]), [y for _, y in D]) for s, D in SETS.items()})
# TF-IDF + logistic regression trained on the same Twitter train split
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); Xtr = vec.fit_transform([x for x, _ in TWtr])
lr = LogisticRegression(max_iter=2000, C=5).fit(Xtr, [y for _, y in TWtr])
report("TF-IDF + regr. logistica", {s: (lr.predict(vec.transform([x for x, _ in D])).tolist(), [y for _, y in D]) for s, D in SETS.items()})
