import importlib.util, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("relabel_reply", R / "scripts" / "data" / "relabel_reply.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def test_dubious_picks_extremes_of_each_label():
    p = np.array([0.9, 0.1, 0.8, 0.2, 0.05, 0.95, 0.5])
    y = [0, 0, 0, 1, 1, 1, 1]
    d0, d1 = m.dubious(p, y, 2)
    assert d0 == [0, 2] and d1 == [4, 3]

def test_oof_probs_never_sees_its_own_item():
    texts = ["urgent please reply asap"] * 10 + ["weekly newsletter digest"] * 10 + ["please reply"]
    y = [1] * 10 + [0] * 10 + [1]
    p = m.oof_probs(texts, y, folds=5)
    assert p.shape == (21,) and p[:10].mean() > 0.5 > p[10:20].mean()
