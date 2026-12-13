"""Blind predictions for the laya-text review: laya-mt vs laya-text on every text test, anonymized as model_A / model_B.
The key is written OUTSIDE the repo (LAYA_PRIVATE_DIR, default ~/laya-private)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import csv, json, os, random, torch, warnings
warnings.filterwarnings("ignore")
from lab import load, logits
from tasks import QUESTIONS
from datasets import load_dataset
V = json.load(open("datasets/fin_v2.json")); T = json.load(open("data/mt_test.json")); C = json.load(open("data/crypto_sent.json"))
IT = json.load(open("datasets/it_test.json")); idx = json.load(open("datasets/it_idx.json"))
TASKS = [("crypto", "sentiment", C["test_cryptonews"]), ("tweet_en", "sentiment", V["test_twitter"]), ("news_en", "sentiment", V["test_fpb_en"]),
         ("news_de", "sentiment", V["test_fpb_de"]), ("tweet_it_translated", "sentiment", [(IT[str(i)], V["test_twitter"][i][1]) for i in idx]),
         ("sst2_general", "sst2", [(x["sentence"], x["label"]) for x in load_dataset("stanfordnlp/sst2")["validation"]]),
         ("agnews_general", "agnews", [(r["state"], r["y"]) for r in T["agnews"]]), ("event", "event", [(r["state"], r["y"]) for r in T["event"]])]
MODELS = {"laya-mt (in use)": ("laya-mt.safetensors", json.load(open("mt_meta.json"))["temperature"]),
          "laya-text (candidate)": ("kaggle_out_text/laya-text-v1-fp16.safetensors", json.load(open("kaggle_out_text/mt_meta.json"))["temperature"])}
names = list(MODELS); random.Random(777).shuffle(names); letters = dict(zip("AB", names)); probs = {}
for L, name in letters.items():
    w, temps = MODELS[name]; cfg, tok, m = load("laya/multilingual", w); m.eval()
    for tname, task, data in TASKS:
        k = len(QUESTIONS[task]["crit"]); lg = logits(m, tok, cfg, [x for x, _ in data], QUESTIONS[task])[:, :k]
        probs[(L, tname)] = torch.softmax(lg / temps[task], -1).numpy()
    del m; torch.mps.empty_cache(); print("done", L, flush=True)
rows = []
for tname, task, data in TASKS:
    labels = list(QUESTIONS[task]["crit"])
    for i, (x, y) in enumerate(data):
        r = {"task": tname, "text": x, "gold": labels[y]}
        for L in "AB":
            p = probs[(L, tname)][i]; r[f"model_{L}_pred"] = labels[int(p.argmax())]
            for j, lab in enumerate(labels): r[f"model_{L}_p_{lab}"] = round(float(p[j]), 4)
        rows.append(r)
fields = ["task", "text", "gold"] + sorted({f for r in rows for f in r} - {"task", "text", "gold"})
with open("review/blind_predictions_text.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
kd = pathlib.Path(os.environ.get("LAYA_PRIVATE_DIR") or pathlib.Path.home() / "laya-private"); kd.mkdir(parents=True, exist_ok=True)
json.dump(letters, open(kd / "blind_KEY_text.json", "w")); print(len(rows), "rows")
