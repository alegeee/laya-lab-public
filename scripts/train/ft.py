import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, random, time, sys, torch, numpy as np
import torch.nn.functional as F
from lab import *
from datasets import load_dataset
from safetensors.torch import save_file
D = json.load(open("datasets/fin_sent.json")); rng = random.Random(0); torch.manual_seed(0)
sst = load_dataset("stanfordnlp/sst2")["validation"]
SST = [(x["sentence"], x["label"]) for x in sst]
QS = dict(t="choice", ins="What is the sentiment of this movie review?", crit={"negative": None, "positive": None})

def sst_eval(m, tok, cfg):
    X, y = zip(*SST); lg = logits(m, tok, cfg, list(X), QS)[:, :2]
    return round(float((lg.argmax(1).numpy() == np.array(y)).mean()), 3)

cfg, tok, m = load()
m.eval(); print("SST-2 acc before:", sst_eval(m, tok, cfg), flush=True)
EPOCHS, BS = int(sys.argv[1]) if len(sys.argv) > 1 else 2, 16
head = [p for n, p in m.named_parameters() if not n.startswith("encoder.")]
enc = [p for n, p in m.named_parameters() if n.startswith("encoder.")]
opt = torch.optim.AdamW([{"params": enc, "lr": 1e-5}, {"params": head, "lr": 5e-5}], weight_decay=0.01)
steps = EPOCHS * (len(D["train"]) // BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-5, 5e-5], total_steps=steps, pct_start=0.1)
qnames = list(QUESTIONS); step = 0; t0 = time.time()
for ep in range(EPOCHS):
    m.train(); tr = D["train"][:]; rng.shuffle(tr)
    for i in range(0, len(tr) - BS + 1, BS):
        batch = tr[i:i+BS]; groups, targets = [], []
        for text, y in batch:
            q = QUESTIONS[rng.choice(qnames)]  # both phrasings -> robust to wording
            order = list(range(3)); rng.shuffle(order)  # shuffle option order, like upstream training
            ids, mk = build_sequence(tok, text, {"t": q["t"], "ins": q["ins"], "crit": q["crit"]}, 256, cfg["head_max_len"], option_order=order)
            groups.append([{"ids": ids, "markers": mk, "qtype": 0, "target": [0.0]*3, "label": -1, "episode": 0, "ep_step": 0, "ep_len": 1, "src": ""}])
            targets.append(order.index(y))
        b = collate_items(groups, tok.pad_token_id)
        lg, _ = m(b["input_ids"].to(DEV), b["attention_mask"].to(DEV), b["marker_pos"].to(DEV), b["marker_mask"].to(DEV), b["qtype"].to(DEV))
        loss = F.cross_entropy(lg[:, :3], torch.tensor(targets, device=DEV))  # log score = strictly proper
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); step += 1
        if step % 100 == 0: print(f"ep{ep} step {step}/{steps} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
    m.eval()
    X, y = zip(*D["cal"]); lg = logits(m, tok, cfg, list(X), QUESTIONS["v1_plain"]); T = fit_T(lg, list(y))
    print(f"== end of epoch {ep}: cal", metrics(lg, list(y), T), "T", round(T, 3), flush=True)
save_file({k: v.detach().cpu().contiguous() for k, v in m.state_dict().items()}, "laya-fin.safetensors")
json.dump({"T": T}, open("results/laya-fin-T.json", "w"))
print("SST-2 acc after:", sst_eval(m, tok, cfg))
for name, q in QUESTIONS.items():
    X, y = zip(*D["test"]); lg = logits(m, tok, cfg, list(X), q)
    print(f"TEST {name}", metrics(lg, list(y), T))
