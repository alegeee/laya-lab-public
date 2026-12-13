import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, sys, torch, numpy as np
from lab import *
D = json.load(open("datasets/fin_sent.json"))["test"]; IT = json.load(open("datasets/it_test.json")); idx = json.load(open("datasets/it_idx.json"))
EN = [D[i][0] for i in idx]; ITX = [IT[str(i)] for i in idx]; Y = [D[i][1] for i in idx]
def run(name, model_dir, weights=None, T=1.0):
    cfg, tok, m = load(model_dir, weights); m.eval()
    out = {}
    for lang, X in (("EN", EN), ("IT", ITX)):
        lg = logits(m, tok, cfg, X, QUESTIONS["v1_plain"]); out[lang] = metrics(lg, Y, T)
    print(f"{name:28s} EN acc={out['EN']['acc']:.3f} brier={out['EN']['brier']:.3f} | IT acc={out['IT']['acc']:.3f} brier={out['IT']['brier']:.3f} pred_dist_IT={out['IT']['pred_dist']}", flush=True)
    del m; torch.mps.empty_cache()
if __name__ == "__main__":
    run("English original", MODEL_DIR, None, 1.7601518630981445)
    run("inglese migliorata", MODEL_DIR, "laya-fin.safetensors", json.load(open("results/laya-fin-T.json"))["T"])
    run("multilingual original", "laya/multilingual", None, 1.0)
