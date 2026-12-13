"""Blind check for the event-type task: rules vs model on disagreements + random sample, answers shuffled as X/Y."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import csv, json, os, random, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from lab import load, logits
from tasks import QUESTIONS, EVENT_LABELS
T = json.load(open("data/mt_test.json"))["event"]; M = json.load(open("mt_meta.json"))["temperature"]["event"]
cfg, tok, m = load("laya/multilingual", "laya-mt.safetensors"); m.eval()
p = torch.softmax(logits(m, tok, cfg, [r["state"] for r in T], QUESTIONS["event"])[:, :12] / M, -1).numpy()
rng = random.Random(5); pred = p.argmax(1); y = np.array([r["y"] for r in T])
dis = [i for i in range(len(T)) if pred[i] != y[i]]; agr = [i for i in range(len(T)) if pred[i] == y[i]]
pick = rng.sample(dis, min(90, len(dis))) + rng.sample(agr, 60); rng.shuffle(pick)
rows, key = [], []
for n, i in enumerate(pick):
    a, b = EVENT_LABELS[y[i]], EVENT_LABELS[pred[i]]; flip = rng.random() < 0.5
    x, z = (b, a) if flip else (a, b)
    rows.append({"id": n, "headline": T[i]["state"], "answer_X": x, "answer_Y": z})
    key.append({"id": n, "X": "model" if flip else "rules", "Y": "rules" if flip else "model", "agree": a == b})
with open("review/event_check_blind.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "headline", "answer_X", "answer_Y"]); w.writeheader(); w.writerows(rows)
kd = pathlib.Path(os.environ.get("LAYA_PRIVATE_DIR") or pathlib.Path.home() / "laya-private"); kd.mkdir(parents=True, exist_ok=True)
json.dump(key, open(kd / "event_check_KEY.json", "w"))
print(f"disagreements in the test: {len(dis)}/{len(T)}; file: {len(rows)} rows (90 disagreements + 60 agreements)")
