import numpy as np
import sec_eval as se

def test_threshold_respects_false_alarm_rate():
    p = np.r_[np.arange(100) / 100, np.full(10, 0.995)]; y = np.r_[np.zeros(100, int), np.ones(10, int)]
    th = se.threshold_for_fpr(p, y, 0.02); r = se.rates(p, y, th)
    assert r["false_alarms"] <= 0.02 and r["recall"] == 1.0 and 0.97 < th <= 0.98

def test_rates_and_macro_f1():
    p = np.array([0.1, 0.9, 0.8, 0.2]); y = np.array([0, 1, 0, 1])
    assert se.rates(p, y, 0.5) == {"false_alarms": 0.5, "recall": 0.5, "precision": 0.5}
    assert se.macro_f1((p >= 0.5).astype(int), y) == 0.5

def test_ece_perfect_and_bad():
    y = np.array([0, 1] * 50)
    assert se.ece(y.astype(float), y) == 0.0 and abs(se.ece(np.full(100, 0.9), y) - 0.4) < 1e-9

def test_verdict():
    assert se.verdict(0.7, 0.6) == "suspicious" and se.verdict(0.5, 0.6) == "legitimate"


def test_threshold_saturated_scores_stay_under_limit():
    from sec_eval import threshold_for_fpr, rates
    p = [1.0] * 10 + [0.1] * 90; y = [0] * 100
    th = threshold_for_fpr(p, y, 0.02)
    assert rates(p, y, th)["false_alarms"] <= 0.02
