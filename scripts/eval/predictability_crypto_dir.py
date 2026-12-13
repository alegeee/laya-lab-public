"""(1) crypto move size from news; (2) direction (up/down/flat) from news text and from Laya sentiment.
Direction label: flat if |move| < normal move (ratio < 1), else sign of the move. Train <2025, test 2025-26."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, collections, numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
def dirlab(r): return 2 if r["ratio"] < 1 else (1 if r["ret"] > 0 else 0)          # 0 down, 1 up, 2 flat
def tfidf(tr, te, ytr):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=150000)
    m = LogisticRegression(max_iter=3000, C=2, class_weight="balanced").fit(v.fit_transform([r["text"] for r in tr]), ytr)
    return m.predict_proba(v.transform([r["text"] for r in te]))
def dir_report(name, P, te):
    y = np.array([dirlab(r) for r in te]); ret = np.array([r["ret"] for r in te])
    s = f"{name:40s}"
    for q in (0.4, 0.5, 0.6):
        up = P[:, 1] >= q; dn = P[:, 0] >= q; sel = up | dn
        if sel.sum() < 30: continue
        side = np.where(up, 1, -1)[sel]; hit = (np.sign(ret[sel]) == side).mean(); bp = (side * ret[sel]).mean() * 1e4
        s += f" | p>={q}: {sel.sum():5d} signals, right direction {hit:.0%}, mean return {bp:+.1f}bp"
    print(s)
M = [r for r in json.load(open("data/moves.json")) if r["sym"] in ("BTCUSD", "ETHUSD")]
tr = [r for r in M if r["split"] != "test"]; te = [r for r in M if r["split"] == "test"]
y = np.array([r["y"] for r in te]); print(f"CRYPTO: train {len(tr)}, test {len(te)}, base 'large' {(y==2).mean():.0%}")
P = tfidf(tr, te, [r["y"] for r in tr])
for q in (0.5, 0.6, 0.7):
    sel = P[:, 2] >= q
    if sel.sum() >= 30: print(f"   TF-IDF move P(large)>={q}: {sel.sum()} news items, actually large {(y[sel]==2).mean():.0%}")
pre = [r for r in te if r["pre_ratio"] is not None]; yp = np.array([r["y"] for r in pre]); hi = np.array([r["pre_ratio"] >= 2 for r in pre])
print(f"   check: if the previous hour was already volatile (>=2x): {hi.sum()} news items, actually large {(yp[hi]==2).mean():.0%}")
print("\nDIRECTION (base: 50% right direction, 0bp)")
dir_report("crypto, TF-IDF", tfidf(tr, te, [dirlab(r) for r in tr]), te)
O = json.load(open("data/moves_offhours.json")); otr = [r for r in O if r["split"] != "test"]; ote = [r for r in O if r["split"] == "test"]
dir_report("off-hours stocks, TF-IDF", tfidf(otr, ote, [dirlab(r) for r in otr]), ote)
# Laya sentiment as a direction predictor (multi-task model, MLX)
import laya_mlx as laya
from tasks import QUESTIONS
T = json.load(open("mt_meta.json"))["temperature"]["sentiment"]; a = laya.load("models/laya-mt-mlx")
Q = {"s": {"type": "choice", "instructions": QUESTIONS["sentiment"]["ins"], "criteria": list(QUESTIONS["sentiment"]["crit"])}}
def laya_P(rs):
    out = []
    for r in rs:
        pr = a.system_one(r["text"], Q)["answers"]["s"]["probabilities"]; p = np.array([pr["bearish"], pr["bullish"], pr["neutral"]]) ** (1 / T)
        out.append(p / p.sum())
    return np.array(out)                       # columns: 0 bearish->down, 1 bullish->up, 2 neutral
dir_report("crypto, sentiment Laya", laya_P(te), te)
dir_report("off-hours stocks, sentiment Laya", laya_P(ote), ote)
