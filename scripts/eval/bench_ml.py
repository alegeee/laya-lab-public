import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, time, statistics, warnings, numpy as np
warnings.filterwarnings("ignore")
import laya_mlx as laya
D=json.load(open("datasets/fin_sent.json"))["test"]; IT=json.load(open("datasets/it_test.json")); idx=json.load(open("datasets/it_idx.json"))
LAB=["bearish","bullish","neutral"]
Q={"s":{"type":"choice","instructions":"What is the sentiment of this financial text for the asset it mentions?","criteria":LAB}}
a=laya.load("models/laya-fin-ml-mlx"); a.system_one("warmup",Q)
for lang,X in (("EN",[D[i][0] for i in idx]),("IT",[IT[str(i)] for i in idx])):
    lat=[];ok=0
    for x,i in zip(X,idx):
        t=time.perf_counter(); r=a.system_one(x,Q)["answers"]["s"]; lat.append((time.perf_counter()-t)*1000); ok+=r["choice"]==LAB[D[i][1]]
    print(f"MLX multilingue migliorata {lang}: acc={ok/len(idx):.3f} latenza mediana={statistics.median(lat):.1f}ms")
