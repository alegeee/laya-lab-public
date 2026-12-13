"""laya-reply gate helpers. p = probability of 'needs_reply', y = 1 needs_reply / 0 no_reply."""
import numpy as np
def threshold_for_recall(p, y, min_recall=0.9):
    """Highest threshold t such that p >= t keeps at least min_recall of the positives."""
    pos = np.sort(np.asarray(p, float)[np.asarray(y) == 1])
    if len(pos) == 0: return 0.5
    return float(pos[int(np.floor((1 - min_recall) * len(pos) + 1e-9))])
def verdict(p, th): return "needs a reply" if p >= th else "read only"
