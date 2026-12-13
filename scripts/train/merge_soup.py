"""Model soup: weighted average of the model in use (laya-mt) and a candidate (same base, same architecture).
The mixing weight is chosen on CAL data only (never on the test sets); per-task temperatures are refitted on cal.
Usage: scripts/train/merge_soup.py <candidate weights> <out name>"""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, sys, random, numpy as np, torch, torch.nn.functional as F, warnings
warnings.filterwarnings("ignore")
from safetensors.torch import load_file, save_file
from lab import load, logits
from tasks import QUESTIONS
CAND, OUT = sys.argv[1], sys.argv[2]
A = load_file("laya-mt.safetensors"); B = {k: v.float() for k, v in load_file(CAND).items()}
CAL = json.load(open("kaggle/pkg_mt/mt_data.json"))["cal"]; rng = random.Random(0)
bytask = {}
for r in CAL: bytask.setdefault(r["task"], []).append(r)
S = {t: rng.sample(v, min(400, len(v))) for t, v in bytask.items()}          # cal sample per task
def cal_eval(sd):
    cfg, tok, m = load("laya/multilingual"); m.load_state_dict(sd); m.eval(); out = {}
    for t, rs in S.items():
        k = len(QUESTIONS[t]["crit"]); lg = logits(m, tok, cfg, [r["state"] for r in rs], QUESTIONS[t])[:, :k]; y = torch.tensor([r["y"] for r in rs])
        T = min(np.exp(np.linspace(np.log(0.2), np.log(5), 80)), key=lambda T: F.cross_entropy(lg / T, y).item())
        out[t] = ((lg.argmax(1) == y).float().mean().item(), float(T))
    del m; torch.mps.empty_cache(); return out
base = cal_eval(A); print("laya-mt (cal):", {t: round(a, 3) for t, (a, _) in base.items()}, flush=True)
best = None
for a in (0.3, 0.5, 0.7):
    sd = {k: (a * B[k] + (1 - a) * A[k]) if A[k].is_floating_point() else A[k] for k in A}; r = cal_eval(sd)
    shared = [t for t in base if t in r]; ok_move = r["move"][0] >= base["move"][0] - 0.005
    score = np.mean([r[t][0] for t in r]); print(f"alpha {a} (cal):", {t: round(x, 3) for t, (x, _) in r.items()}, "| move kept:", ok_move, flush=True)
    if ok_move and (best is None or score > best[0]): best = (score, a, sd, r)
if best is None: print("NO merge keeps the move task on cal"); sys.exit()
_, a, sd, r = best
save_file({k: v.contiguous() for k, v in sd.items()}, f"{OUT}.safetensors")
json.dump({"temperature": {t: T for t, (_, T) in r.items()}, "alpha": a, "cand": CAND}, open(f"{OUT}-meta.json", "w"), indent=1)
print(f"SCELTO alpha={a} -> {OUT}.safetensors (chosen on cal only)")
