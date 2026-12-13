import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, time, statistics, warnings, numpy as np
warnings.filterwarnings("ignore")
import laya_mlx as laya
D = json.load(open("datasets/fin_sent.json")); LAB = ["bearish", "bullish", "neutral"]
Q = {"s": {"type": "choice", "instructions": "What is the sentiment of this financial text for the asset it mentions?",
           "criteria": ["bearish", "bullish", "neutral"]}}
for name in ("laya-orig-mlx", "laya-fin-mlx"):
    a = laya.load(f"models/{name}")
    a.system_one("warmup", Q)
    lat, P, Y = [], [], []
    for text, y in D["test"]:
        t = time.perf_counter(); r = a.system_one(text, Q)["answers"]["s"]; lat.append((time.perf_counter() - t) * 1000)
        P.append([r["probabilities"][l] for l in LAB]); Y.append(y)
    P, Y = np.array(P), np.array(Y)
    acc = (P.argmax(1) == Y).mean(); brier = ((P - np.eye(3)[Y]) ** 2).sum(1).mean()
    print(f"{name}: acc={acc:.3f} brier={brier:.3f} latenza mediana={statistics.median(lat):.1f}ms p95={np.percentile(lat,95):.1f}ms")
