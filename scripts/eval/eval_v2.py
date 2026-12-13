import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from lab import *
V = json.load(open("datasets/fin_v2.json"))
SETS = {"Tweet": V["test_twitter"], "News EN": V["test_fpb_en"], "News DE": V["test_fpb_de"]}
print("per test: acc | macroF1 | neutral->signal | bullish prec/recall | bearish prec/recall")
for name, mdir, w in (("EN original", MODEL_DIR, None), ("EN round1", MODEL_DIR, "laya-fin.safetensors"), ("EN round2", MODEL_DIR, "laya-fin-v2.safetensors"),
                      ("ML original", "laya/multilingual", None), ("ML round1", "laya/multilingual", "laya-fin-ml.safetensors"), ("ML round2", "laya/multilingual", "laya-fin-ml-v2.safetensors")):
    cfg, tok, m = load(mdir, w); m.eval(); print(f"--- {name}", flush=True)
    for s, D in SETS.items():
        P = logits(m, tok, cfg, [x for x, _ in D], QUESTIONS["v1_plain"]).argmax(1).numpy(); Y = np.array([y for _, y in D])
        pr = lambda k: ((P==k)&(Y==k)).sum()/max(1,(P==k).sum()); rc = lambda k: ((P==k)&(Y==k)).sum()/max(1,(Y==k).sum())
        f1 = np.mean([2*((P==k)&(Y==k)).sum()/max(1,(P==k).sum()+(Y==k).sum()) for k in range(3)])
        print(f"   {s:11s} acc {(P==Y).mean():.3f} | F1 {f1:.3f} | neutral->signal {((Y==2)&(P!=2)).sum()/(Y==2).sum():.2f} | bull {pr(1):.2f}/{rc(1):.2f} | bear {pr(0):.2f}/{rc(0):.2f}", flush=True)
    del m; torch.mps.empty_cache()
print("END EVAL")
