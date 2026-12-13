"""laya-sec gate helpers. p = probability of 'suspicious', y = 0 legitimate / 1 suspicious."""
import numpy as np
def threshold_for_fpr(p, y, max_fpr=0.02):
    neg = np.sort(np.asarray(p, float)[np.asarray(y) == 0])
    if len(neg) == 0: return 0.5
    k = int(np.floor(max_fpr * len(neg)))
    return float(np.nextafter(neg[len(neg) - k - 1], np.inf)) if k < len(neg) else 0.0
def rates(p, y, th):
    p, y = np.asarray(p, float), np.asarray(y); f = p >= th
    m = lambda a: float(a.mean()) if a.size else float("nan")
    return {"false_alarms": m(f[y == 0]), "recall": m(f[y == 1]), "precision": m(y[f] == 1)}
def macro_f1(pred, y, k=2):
    pred, y = np.asarray(pred), np.asarray(y)
    return float(np.mean([2 * ((pred == c) & (y == c)).sum() / max(1, (pred == c).sum() + (y == c).sum()) for c in range(k)]))
def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y); idx = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)
def verdict(p, th): return "suspicious" if p >= th else "legitimate"
