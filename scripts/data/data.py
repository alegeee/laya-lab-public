import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
from datasets import load_dataset
import json, random
d = load_dataset("zeroshot/twitter-financial-news-sentiment")
tr = [(x["text"], x["label"]) for x in d["train"]]; te = [(x["text"], x["label"]) for x in d["validation"]]
random.Random(0).shuffle(tr)
cal, train = tr[:1000], tr[1000:]   # cal: temperature / model selection; train: fine-tune; test: untouched
json.dump({"train": train, "cal": cal, "test": te}, open("datasets/fin_sent.json", "w"))
print({k: len(v) for k, v in {"train": train, "cal": cal, "test": te}.items()})
