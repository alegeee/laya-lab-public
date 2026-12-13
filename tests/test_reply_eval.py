import numpy as np
import reply_eval as rv, sec_eval as se

def test_threshold_for_recall_exact():
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.05]); y = np.array([1] * 10 + [0])
    th = rv.threshold_for_recall(p, y, 0.9); assert th == 0.2 and se.rates(p, y, th)["recall"] == 0.9

def test_threshold_for_recall_ties_and_edges():
    p = np.array([0.5] * 4 + [0.1]); y = np.array([1, 1, 1, 1, 0])
    assert rv.threshold_for_recall(p, y, 0.9) == 0.5
    assert rv.threshold_for_recall(np.array([0.3]), np.array([0]), 0.9) == 0.5  # no positives
    assert rv.threshold_for_recall(np.array([0.3, 0.7]), np.array([1, 1]), 1.0) == 0.3

def test_recall_always_reached():
    rng = np.random.default_rng(0); p = rng.random(1000); y = (rng.random(1000) < 0.35).astype(int)
    for r in (0.8, 0.9, 0.95): assert se.rates(p, y, rv.threshold_for_recall(p, y, r))["recall"] >= r

def test_verdict():
    assert rv.verdict(0.6, 0.4) == "needs a reply" and rv.verdict(0.3, 0.4) == "read only"
