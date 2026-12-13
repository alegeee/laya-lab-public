"""Laya lab: batched eval / calibration / fine-tuning of Laya typed-decisions on financial sentiment."""
import json, math, os, sys, time, random
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "laya"))
from rl_common import QTYPES, build_model, build_sequence, collate_items, ece_score, render_options
from safetensors.torch import load_file
from transformers import AutoTokenizer

MODEL_DIR = os.path.join(os.path.dirname(__file__), "laya", "typed-decisions")
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LABELS = ["bearish", "bullish", "neutral"]  # dataset order

def load(model_dir=MODEL_DIR, weights=None):
    cfg = json.load(open(os.path.join(model_dir, "rl_agent_config.json")))
    tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    m = build_model(cfg, encoder_dir=os.path.join(model_dir, "encoder"))
    m.load_state_dict(load_file(weights or os.path.join(model_dir, "model.safetensors")), strict=True)
    m.encoder.config.reference_compile = False
    return cfg, tok, m.to(DEV)

QUESTIONS = {
 "v1_plain": dict(t="choice", ins="What is the sentiment of this financial text for the asset it mentions?",
                  crit={"bearish": None, "bullish": None, "neutral": None}),
 "v2_desc": dict(t="choice", ins="Classify the market sentiment expressed in this financial news or tweet.",
                 crit={"bearish": "negative for the price: losses, downgrades, misses, cuts, selling",
                       "bullish": "positive for the price: gains, upgrades, beats, raises, buying",
                       "neutral": "no clear positive or negative implication for the price, factual or mixed"}),
}

def items_for(tok, cfg, texts, q):
    out = []
    for s in texts:
        ids, mk = build_sequence(tok, s, {"t": q["t"], "ins": q["ins"], "crit": q["crit"]}, 256, cfg["head_max_len"])
        out.append([{"ids": ids, "markers": mk, "qtype": QTYPES[q["t"]], "target": [0.0]*len(mk), "label": -1,
                     "episode": 0, "ep_step": 0, "ep_len": 1, "src": ""}])
    return out

def logits(m, tok, cfg, texts, q, bs=64, train=False):
    res = []
    for i in range(0, len(texts), bs):
        b = collate_items(items_for(tok, cfg, texts[i:i+bs], q), tok.pad_token_id)
        with torch.set_grad_enabled(train):
            lg, _ = m(b["input_ids"].to(DEV), b["attention_mask"].to(DEV), b["marker_pos"].to(DEV),
                      b["marker_mask"].to(DEV), b["qtype"].to(DEV))
        res.append(lg if train else lg.float().cpu())   # all options (callers slice to k)
    return torch.cat(res)

def metrics(lg, y, T=1.0):
    p = torch.softmax(lg / T, -1).numpy(); y = np.asarray(y)
    pred = p.argmax(1); acc = (pred == y).mean()
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
    onehot = np.eye(3)[y]; brier = ((p - onehot) ** 2).sum(1).mean()
    ece = ece_score(p.max(1), (pred == y).astype(float))
    f1 = np.mean([2*((pred==k)&(y==k)).sum()/max(1,((pred==k).sum()+(y==k).sum())) for k in range(3)])
    return dict(acc=round(acc,3), macroF1=round(f1,3), nll=round(nll,3), brier=round(brier,3), ece=round(ece,3),
                pred_dist=[round((pred==k).mean(),2) for k in range(3)])

def fit_T(lg, y):
    best = min(np.exp(np.linspace(np.log(0.05), np.log(10), 200)),
               key=lambda T: -np.log(np.clip(torch.softmax(lg/T,-1).numpy()[np.arange(len(y)), y],1e-12,1)).mean())
    return float(best)
