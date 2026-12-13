"""Upgrade 1 sanity check before any training: does news TEXT predict the 60-min move size beyond trivial baselines?"""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, collections, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
R = json.load(open("data/moves.json")); tr = [r for r in R if r["split"] == "train"]; te = [r for r in R if r["split"] == "test"]
yte = np.array([r["y"] for r in te])
def show(name, pred, proba_large=None):
    pred = np.array(pred); acc = (pred == yte).mean(); f1 = f1_score(yte, pred, average="macro")
    s = f"{name:34s} acc {acc:.3f}  macroF1 {f1:.3f}"
    if proba_large is not None:
        for q in (0.5, 0.7):
            sel = proba_large >= q
            if sel.sum(): s += f" | P(large)>={q}: {sel.sum():4d} news items, actually large {(yte[sel]==2).mean():.0%}"
    print(s)
maj = collections.Counter(r["y"] for r in tr).most_common(1)[0][0]; show("tirare a indovinare (classe piu' comune)", [maj] * len(te))
per = collections.defaultdict(collections.Counter)
for r in tr: per[r["sym"]][r["y"]] += 1
show("symbol only", [per[r["sym"]].most_common(1)[0][0] for r in te])
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)
Xtr = vec.fit_transform([r["text"] for r in tr]); Xte = vec.transform([r["text"] for r in te])
lr = LogisticRegression(max_iter=3000, C=2, class_weight="balanced").fit(Xtr, [r["y"] for r in tr])
P = lr.predict_proba(Xte); show("TF-IDF on the text", P.argmax(1), P[:, 2])
print("base rate 'large' in the test:", f"{(yte==2).mean():.0%}")
# which words push toward a large move (sanity: should be event-like words, not ticker names)
coef = lr.coef_[2] - lr.coef_[0]; names = np.array(vec.get_feature_names_out())
print("words -> large move:", ", ".join(names[np.argsort(-coef)[:25]]))
print("words -> small move:", ", ".join(names[np.argsort(coef)[:15]]))
