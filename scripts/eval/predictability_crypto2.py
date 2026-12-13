"""Crypto round 2: move size in the 60 min after news. Text vs previous-hour volatility vs both. Train <2024-07, test 2025+."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy.sparse import hstack, csr_matrix
R = json.load(open("data/moves_crypto.json")); tr = [r for r in R if r["split"] == "train"]; te = [r for r in R if r["split"] == "test"]
y = np.array([r["y"] for r in te]); ytr = [r["y"] for r in tr]
print(f"test n={len(te)}, base 'large' {(y==2).mean():.0%}")
def show(name, P):
    s = f"{name:30s} macroF1 {f1_score(y, P.argmax(1), average='macro'):.3f}"
    for q in (0.5, 0.6, 0.7):
        sel = P[:, 2] >= q
        if sel.sum() >= 30: s += f" | P(large)>={q}: {sel.sum():5d}, actually large {(y[sel]==2).mean():.0%}"
    print(s)
vf = lambda rs: np.array([[np.log1p(r["pre"]), r["pre"] >= 2, r["pre"] >= 3] for r in rs], dtype=float)
m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(vf(tr), ytr); show("previous-hour volatility only", m.predict_proba(vf(te)))
v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=150000)
Xtr, Xte = v.fit_transform([r["text"] for r in tr]), v.transform([r["text"] for r in te])
m = LogisticRegression(class_weight="balanced", max_iter=3000, C=2).fit(Xtr, ytr); show("text only (TF-IDF)", m.predict_proba(Xte))
m = LogisticRegression(class_weight="balanced", max_iter=3000, C=2).fit(hstack([Xtr, csr_matrix(vf(tr) * 3)]), ytr)
show("text + volatility ", m.predict_proba(hstack([Xte, csr_matrix(vf(te) * 3)])))
