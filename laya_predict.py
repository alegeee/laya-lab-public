"""Portable Laya predictor (PyTorch): CUDA, Apple MPS or CPU. Weights are looked up in LAYA_WEIGHTS_DIR (default: the repo root)."""
import json, os, pathlib, sys
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parent
LAYA_DIR = pathlib.Path(os.environ.get("LAYA_DIR") or ROOT / "laya")
WEIGHTS_DIR = pathlib.Path(os.environ.get("LAYA_WEIGHTS_DIR") or ROOT)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(LAYA_DIR))
from tasks import QUESTIONS
from rl_common import QTYPES, build_model, build_sequence, collate_items
from safetensors.torch import load_file
from transformers import AutoTokenizer
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
META = {"text": "laya-text-meta.json", "mt": "mt_meta.json", "sec": "laya-sec-meta.json", "reply": "laya-reply-meta.json"}

class Laya:
    def __init__(self, weights, meta):
        md = LAYA_DIR / "multilingual"; self.cfg = json.load(open(md / "rl_agent_config.json"))
        self.tok = AutoTokenizer.from_pretrained(str(md / "tokenizer")); m = build_model(self.cfg, encoder_dir=str(md / "encoder"))
        m.load_state_dict({k: v.float() for k, v in load_file(str(weights)).items()}, strict=True)
        m.encoder.config.reference_compile = False; self.m = m.to(DEV).eval()
        meta = json.load(open(meta)); self.T = meta["temperature"]; self.threshold = meta.get("threshold", {})

    @torch.no_grad()
    def probs(self, task, states, bs=32):
        """Calibrated probabilities, one row per text, columns in the order of QUESTIONS[task]["crit"]."""
        q = QUESTIONS[task]; k = len(q["crit"]); out = []
        for i in range(0, len(states), bs):
            items = []
            for s in states[i:i + bs]:
                ids, mk = build_sequence(self.tok, s, {"t": q["t"], "ins": q["ins"], "crit": q["crit"]}, 256, self.cfg["head_max_len"])
                items.append([{"ids": ids, "markers": mk, "qtype": QTYPES["choice"], "target": [0.0] * len(mk), "label": -1, "episode": 0, "ep_step": 0, "ep_len": 1, "src": ""}])
            b = collate_items(items, self.tok.pad_token_id)
            lg, _ = self.m(b["input_ids"].to(DEV), b["attention_mask"].to(DEV), b["marker_pos"].to(DEV), b["marker_mask"].to(DEV), b["qtype"].to(DEV))
            out.append(torch.softmax(lg[:, :k].float() / self.T[task], -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, k))

def specialist(name):
    """Laya model 'text', 'mt', 'sec' or 'reply', or None when its weights have not been trained yet."""
    w = WEIGHTS_DIR / f"laya-{name}.safetensors"
    return Laya(w, ROOT / META[name]) if w.exists() else None
