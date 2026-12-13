"""Laya multi-task fine-tune (for laya-reply: reply + SST-2/AG News replay; same code as pkg_sec). Runs on a Kaggle GPU.
All tasks mixed, fp16, from the ORIGINAL multilingual Laya; per-task temperatures fitted on held-out cal data.
Outputs: laya-mt.safetensors, mt_meta.json (run.py renames them to laya-sec-v1-*)."""
import glob, json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tasks import QUESTIONS
SMOKE = os.environ.get("SMOKE") == "1"; OUT = os.environ.get("OUT", "/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
LAYA = os.environ.get("LAYA_DIR")
if not LAYA:  # download the original multilingual checkpoint + shared code from the official HF repo
    from huggingface_hub import snapshot_download
    LAYA = snapshot_download("convaiinnovations/laya", allow_patterns=["rl_common.py", "multilingual/*"])
sys.path.insert(0, LAYA)
from rl_common import QTYPES, build_model, build_sequence, collate_items
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
MD = os.path.join(LAYA, "multilingual")
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
cfg = json.load(open(os.path.join(MD, "rl_agent_config.json"))); tok = AutoTokenizer.from_pretrained(os.path.join(MD, "tokenizer"))
model = build_model(cfg, encoder_dir=os.path.join(MD, "encoder")); model.load_state_dict(load_file(os.path.join(MD, "model.safetensors")), strict=True)
model.encoder.config.reference_compile = False; model.to(DEV)
data_path = os.environ.get("DATA") or glob.glob("/kaggle/input/**/mt_data.json", recursive=True)[0]
D = json.load(open(data_path)); rng = random.Random(0); torch.manual_seed(0)
if SMOKE: D = {"train": D["train"][:96], "cal": D["cal"][:64]}
def encode(rec, shuffle):
    q = QUESTIONS[rec["task"]]; k = len(q["crit"]); order = list(range(k))
    if shuffle: rng.shuffle(order)
    ids, mk = build_sequence(tok, rec["state"], {"t": q["t"], "ins": q["ins"], "crit": q["crit"]}, 256, cfg["head_max_len"], option_order=order)
    if len(mk) != k: return None
    return {"ids": ids, "markers": mk, "qtype": QTYPES["choice"], "target": [0.0] * k, "label": -1, "episode": 0, "ep_step": 0,
            "ep_len": 1, "src": rec["task"], "y": order.index(rec["y"]), "order": order}
def batches(recs, bs, shuffle):
    items = [it for it in (encode(r, shuffle) for r in recs) if it]
    idx = list(range(len(items)))
    if shuffle: rng.shuffle(idx)
    chunks = [idx[i:i + bs * 50] for i in range(0, len(idx), bs * 50)]          # length-bucket inside chunks
    out = []
    for c in chunks:
        c = sorted(c, key=lambda i: len(items[i]["ids"]))
        out += [[items[i] for i in c[j:j + bs]] for j in range(0, len(c), bs)]
    if shuffle: rng.shuffle(out)
    return out
def fwd(b):
    c = collate_items([[it] for it in b], tok.pad_token_id)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
        lg, act = model(c["input_ids"].to(DEV), c["attention_mask"].to(DEV), c["marker_pos"].to(DEV), c["marker_mask"].to(DEV), c["qtype"].to(DEV))
    return lg.float(), act.float(), torch.tensor([it["y"] for it in b], device=DEV)
# ---------------- stage 1: multi-task fine-tune
EPOCHS, BS = (1, 8) if SMOKE else (2, 32)
enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]; head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
opt = torch.optim.AdamW([{"params": enc, "lr": 2e-5}, {"params": head, "lr": 5e-5}], weight_decay=0.01)
nb = len(batches(D["train"], BS, False)); total = EPOCHS * nb
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5, 5e-5], total_steps=total, pct_start=0.06)
scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda"); step, t0 = 0, time.time()
for ep in range(EPOCHS):
    model.train()
    for b in batches(D["train"], BS, True):
        lg, _, y = fwd(b); loss = F.cross_entropy(lg, y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        if step % 200 == 0 or SMOKE: print(f"stage1 ep{ep} step {step}/{total} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, os.path.join(OUT, f"laya-mt-ep{ep}.safetensors"))
# ---------------- calibration: per-task temperature on cal (unseen in training)
model.eval(); cal = D["cal"][:]; rng.shuffle(cal); calB = cal
@torch.no_grad()
def collect(recs):
    res = []
    for b in batches(recs, 64, False):
        lg, _, y = fwd(b)
        for it, l, yy in zip(b, lg, y): res.append((it["src"], l[:len(it["markers"])].cpu(), int(yy)))
    return res
meta = {"temperature": {}, "cal_acc": {}}
for task in QUESTIONS:
    rs = [(l, y) for s, l, y in collect(calB) if s == task]
    if not rs: continue
    best = min(np.exp(np.linspace(np.log(0.2), np.log(5), 120)),
               key=lambda T: np.mean([-F.log_softmax(l / T, -1)[y].item() for l, y in rs]))
    meta["temperature"][task] = float(best); meta["cal_acc"][task] = float(np.mean([int(l.argmax()) == y for l, y in rs]))
print("calibrazione:", json.dumps(meta), flush=True)
# Abstain (upgrade 3) = per-task threshold on calibrated confidence, fitted locally on cal. The shipped act head
# is saturated (logits ~ +-1400) and is left untouched.
save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, os.path.join(OUT, "laya-mt.safetensors"))
json.dump(meta, open(os.path.join(OUT, "mt_meta.json"), "w"), indent=2); print("DONE", OUT, flush=True)
