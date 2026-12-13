"""Blind side-by-side predictions: original vs fine-tuned Laya, anonymized as model_A / model_B."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import os, csv, json, random, torch
from lab import *
from datasets import load_dataset
D = json.load(open("datasets/fin_sent.json"))
sst = [(x["sentence"], x["label"]) for x in load_dataset("stanfordnlp/sst2")["validation"]]
QS = dict(t="choice", ins="What is the sentiment of this movie review?", crit={"negative": None, "positive": None})
cfg, tok, orig = load(); orig.eval()
T_orig = cfg["temperature_by_options"]["choice:3-5"]; T2_orig = cfg["temperature_by_options"]["choice:2"]
_, _, fin = load(weights="laya-fin.safetensors"); fin.eval()
T_fin = json.load(open("results/laya-fin-T.json"))["T"]
names = ["original", "finetuned"]; random.Random(42).shuffle(names)   # which one is A is hidden
models = {"original": (orig, T_orig, T2_orig), "finetuned": (fin, T_fin, T2_orig)}
rows = []
for task, data, q, k, tidx in (("fin_test_v1", D["test"], QUESTIONS["v1_plain"], 3, 1), ("fin_test_v2", D["test"], QUESTIONS["v2_desc"], 3, 1), ("sst2", sst, QS, 2, 2)):
    X, y = zip(*data); probs = {}
    for letter, name in zip("AB", names):
        m, T3, T2 = models[name]
        lg = logits(m, tok, cfg, list(X), q)[:, :k]
        probs[letter] = torch.softmax(lg / (T3 if k == 3 else T2), -1).numpy()
    labels = list(q["crit"])
    for i, (x, yy) in enumerate(data):
        r = {"task": task, "text": x, "gold": labels[yy]}
        for L in "AB":
            r[f"model_{L}_pred"] = labels[int(probs[L][i].argmax())]
            for j, lab in enumerate(labels): r[f"model_{L}_p_{lab}"] = round(float(probs[L][i][j]), 4)
        rows.append(r)
fields = sorted({f for r in rows for f in r}, key=lambda f: (f not in ("task", "text", "gold"), f))
with open("review/blind_predictions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
kd = pathlib.Path(os.environ.get("LAYA_PRIVATE_DIR") or pathlib.Path.home() / "laya-private"); kd.mkdir(parents=True, exist_ok=True)
json.dump({"model_A": names[0], "model_B": names[1]}, open(kd / "blind_KEY_do_not_share.json", "w"))
print(len(rows), "rows written")
