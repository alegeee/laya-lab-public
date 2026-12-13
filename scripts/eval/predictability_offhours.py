"""Upgrade 1, off-hours: does news text predict the move size (last trade before news -> next 10:00 ET)?"""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, collections, math, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
R = json.load(open("data/moves_offhours.json")); tr = [r for r in R if r["split"] == "train"]; te = [r for r in R if r["split"] == "test"]
yte = np.array([r["y"] for r in te]); print(f"test n={len(te)}, base rate large {(yte==2).mean():.0%}")
def show(name, pred, pl=None):
    pred = np.array(pred); s = f"{name:26s} acc {(pred==yte).mean():.3f} macroF1 {f1_score(yte,pred,average='macro'):.3f}"
    if pl is not None:
        for q in (0.5, 0.6, 0.7):
            sel = pl >= q
            if sel.sum() >= 30: s += f" | P(large)>={q}: {sel.sum():4d}, actually large {(yte[sel]==2).mean():.0%}"
    print(s)
maj = collections.Counter(r["y"] for r in tr).most_common(1)[0][0]; show("tirare a indovinare", [maj] * len(te))
per = collections.defaultdict(collections.Counter)
for r in tr: per[r["sym"]][r["y"]] += 1
show("symbol only", [per[r["sym"]].most_common(1)[0][0] for r in te])
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)
lr = LogisticRegression(max_iter=3000, C=2, class_weight="balanced").fit(vec.fit_transform([r["text"] for r in tr]), [r["y"] for r in tr])
P = lr.predict_proba(vec.transform([r["text"] for r in te])); show("TF-IDF on the text", P.argmax(1), P[:, 2])
for part, rs in (("2021-24", tr), ("2025-26", te)):
    c = collections.defaultdict(list)
    for r in rs: c[r["event"]].append(r["y"] == 2)
    print(f"--- event type -> % large moves ({part})")
    for k, v in sorted(c.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        if len(v) >= 30: p = sum(v) / len(v); print(f"   {str(k):18s} n={len(v):5d}  large {p:.0%} (±{1.96*math.sqrt(p*(1-p)/len(v)):.0%})")
coef = lr.coef_[2] - lr.coef_[0]; names = np.array(vec.get_feature_names_out())
print("words -> large:", ", ".join(names[np.argsort(-coef)[:25]]))
