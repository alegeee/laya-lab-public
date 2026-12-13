"""laya-reply blind predictions: 2 anonymized models (A/B) on test_en and italian (the user's real test is never exported).
The CSV holds third-party texts, so it goes to datasets/reply/ (git-ignored). Key outside the repo."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import os, csv, json, random, torch
from lab import load, logits
from tasks import QUESTIONS, REPLY_LABELS
import reply_data as rd, sec_data as sd
W, META = sys.argv[1], sys.argv[2]
te = json.load(open(rd.REPLY_DIR / "test.json")); IT = json.load(open(_R / "datasets" / "it_reply_test.json"))
TASKS = [("test_en", [(r["text"], r["y"]) for r in te]), ("italian", [(sd.prepare(r["text_it"]), r["y"]) for r in IT])]
MODELS = {"original": (None, 1.0), "laya_reply": (W, json.load(open(META))["temperature"]["reply"])}
names = list(MODELS); random.Random(2028).shuffle(names); letters = dict(zip("AB", names)); probs = {}
for L, n in letters.items():
    w, T = MODELS[n]; cfg, tok, m = load(str(_R / "laya" / "multilingual"), w); m.eval()
    for task, data in TASKS: probs[(L, task)] = torch.softmax(logits(m, tok, cfg, [x for x, _ in data], QUESTIONS["reply"])[:, :2] / T, -1).numpy()
    del m; torch.mps.empty_cache()
rows = []
for task, data in TASKS:
    for i, (x, y) in enumerate(data):
        r = {"task": task, "text": x, "gold": REPLY_LABELS[y]}
        for L in "AB": p = probs[(L, task)][i]; r[f"model_{L}_pred"] = REPLY_LABELS[int(p.argmax())]; r[f"model_{L}_p_needs_reply"] = round(float(p[1]), 4)
        rows.append(r)
OUT = rd.REPLY_DIR / "blind_predictions_reply.csv"
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
kd = pathlib.Path(os.environ.get("LAYA_PRIVATE_DIR") or pathlib.Path.home() / "laya-private"); kd.mkdir(parents=True, exist_ok=True)
with open(kd / "blind_KEY_reply.json", "w") as f: json.dump(letters, f)
print("written", OUT, "; key in", kd)
