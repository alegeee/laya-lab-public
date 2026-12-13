"""Round-2 blind predictions: 3 anonymized models (A/B/C) on all clean test sets."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import os, csv, json, random, torch, warnings
warnings.filterwarnings("ignore")
from lab import *
from datasets import load_dataset
V = json.load(open("datasets/fin_v2.json")); IT = json.load(open("datasets/it_test.json")); idx = json.load(open("datasets/it_idx.json")); tw = V["test_twitter"]
QS = dict(t="choice", ins="What is the sentiment of this movie review?", crit={"negative": None, "positive": None})
TASKS = [("tweet_en", V["test_twitter"], QUESTIONS["v1_plain"]), ("news_en", V["test_fpb_en"], QUESTIONS["v1_plain"]),
         ("news_de", V["test_fpb_de"], QUESTIONS["v1_plain"]), ("tweet_it_translated", [(IT[str(i)], tw[i][1]) for i in idx], QUESTIONS["v1_plain"]),
         ("sst2_general", [(x["sentence"], x["label"]) for x in load_dataset("stanfordnlp/sst2")["validation"]], QS)]
MODELS = {"multilingual_original": ("laya/multilingual", None, 1.0),
          "english_round1": (MODEL_DIR, "laya-fin.safetensors", json.load(open("results/laya-fin-T.json"))["T"]),
          "multilingual_round2": ("laya/multilingual", "laya-fin-ml-v2.safetensors", json.load(open("results/laya-fin-ml-v2-T.json"))["T"])}
names = list(MODELS); random.Random(2026).shuffle(names); letters = dict(zip("ABC", names))
probs = {}
for L, name in letters.items():
    mdir, w, T3 = MODELS[name]; cfg, tok, m = load(mdir, w); m.eval()
    T2 = cfg.get("temperature_by_options", {}).get("choice:2", 1.0)
    for task, data, q in TASKS:
        k = len(q["crit"]); lg = logits(m, tok, cfg, [x for x, _ in data], q)[:, :k]
        probs[(L, task)] = torch.softmax(lg / (T3 if k == 3 else T2), -1).numpy()
    del m; torch.mps.empty_cache(); print("done", L, flush=True)
rows = []
for task, data, q in TASKS:
    labels = list(q["crit"])
    for i, (x, y) in enumerate(data):
        r = {"task": task, "text": x, "gold": labels[y]}
        for L in "ABC":
            p = probs[(L, task)][i]; r[f"model_{L}_pred"] = labels[int(p.argmax())]
            for j, lab in enumerate(labels): r[f"model_{L}_p_{lab}"] = round(float(p[j]), 4)
        rows.append(r)
fields = ["task", "text", "gold"] + sorted({f for r in rows for f in r} - {"task", "text", "gold"})
with open("review/blind_predictions_r2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
kd = pathlib.Path(os.environ.get("LAYA_PRIVATE_DIR") or pathlib.Path.home() / "laya-private"); kd.mkdir(parents=True, exist_ok=True)
json.dump(letters, open(kd / "blind_KEY_r2_do_not_share.json", "w")); print(len(rows), "rows")
