"""Crypto sentiment data: StockTwits-crypto (MIT, author-tagged) for jargon + CryptoNews (MIT) split 60/40 train/test."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, random, numpy as np, pandas as pd
from datasets import load_dataset, concatenate_datasets
rng = random.Random(0); MAP = {0: 0, 1: 2, 2: 1}      # source 0 bearish/1 neutral/2 bullish -> ours 0 bearish/1 bullish/2 neutral
st = pd.read_parquet("data/stocktwits-crypto.parquet"); st = st[st.text.notna() & ~st.text.isin(["nan", "None", ""])]
st = st[st.text.str.split().str.len() >= 6].sample(frac=1, random_state=1)
stw = pd.concat([st[st.label == k].head(5000) for k in (0, 1, 2)]).sample(frac=1, random_state=2)
my = concatenate_datasets([load_dataset("Myashka/CryptoNews")[s] for s in ("train", "validation")])
cn = [((r["title"] if r["text"] in (None, "None") else r["title"] + ". " + r["text"])[:600], MAP[int(r["sentiment"])]) for r in my]
seen, uniq = set(), []
for t, y in cn:
    k = " ".join(t.lower().split())[:120]
    if k not in seen: seen.add(k); uniq.append((t, y))
rng.shuffle(uniq); n = int(len(uniq) * 0.6)
out = {"train_stocktwits": [(t, MAP[int(l)]) for t, l in zip(stw.text, stw.label)], "train_cryptonews": uniq[:n], "test_cryptonews": uniq[n:]}
json.dump(out, open("data/crypto_sent.json", "w")); print({k: len(v) for k, v in out.items()}, "| CryptoNews duplicates removed:", len(cn) - len(uniq))
