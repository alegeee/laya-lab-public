import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, time, torch
from lab import *
D = json.load(open("datasets/fin_sent.json"))
cfg, tok, m = load(); m.eval()
T0 = cfg["temperature_by_options"]["choice:3-5"]
for name, q in QUESTIONS.items():
    for split in ("cal", "test"):
        X, y = zip(*D[split]); t = time.time()
        lg = logits(m, tok, cfg, list(X), q)
        if split == "cal": T = fit_T(lg, list(y)); torch.save(lg, f"lg_{name}_cal.pt")
        print(f"{name} {split} n={len(y)} ({time.time()-t:.0f}s)")
        print("   T ufficiale", T0, metrics(lg, list(y), T0))
        if split == "test": print("   T rifittata", round(T,3), metrics(lg, list(y), T))
