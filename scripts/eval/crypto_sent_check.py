"""Crypto sentiment pre-check on an independent test (Myashka/CryptoNews, 1151 texts, MIT):
current Laya multi-task vs TF-IDF trained on StockTwits-crypto vs CryptoBERT (ElKulako/cryptobert)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
from datasets import load_dataset, concatenate_datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
# ours: 0 bearish, 1 bullish, 2 neutral.  Myashka: sentiment 0 bearish, 1 neutral, 2 bullish.  StockTwits: 0 bearish, 1 neutral, 2 bullish
MAP = {0: 0, 1: 2, 2: 1}
my = load_dataset("Myashka/CryptoNews"); my = concatenate_datasets([my["train"], my["validation"]])
X = [(r["title"] if r["text"] in (None, "None") else (r["title"] + ". " + r["text"]))[:600] for r in my]
y = np.array([MAP[int(r["sentiment"])] for r in my])
print(f"test CryptoNews n={len(y)}  distribuzione ribassista/rialzista/neutro: {[round((y==k).mean(),2) for k in range(3)]}")
def rep(name, pred):
    pred = np.array(pred); print(f"{name:34s} acc {(pred==y).mean():.3f}  macroF1 {f1_score(y, pred, average='macro'):.3f}  | neutral->signal {((y==2)&(pred!=2)).sum()/(y==2).sum():.2f}")
from lab import load, logits
from tasks import QUESTIONS
cfg, tok, m = load("laya/multilingual", "laya-mt.safetensors"); m.eval()
rep("Laya multi-task (current)", logits(m, tok, cfg, X, QUESTIONS["sentiment"])[:, :3].argmax(1).numpy()); del m
st = pd.read_parquet("data/stocktwits-crypto.parquet"); st = st[st.text.notna() & ~st.text.isin(["nan", "None", ""])].sample(frac=1, random_state=0)
tr = pd.concat([st[st.label == k].head(20000) for k in (0, 1, 2)])
v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)
lr = LogisticRegression(max_iter=3000, C=2, class_weight="balanced").fit(v.fit_transform(tr.text), tr.label.map(MAP))
rep("TF-IDF trained on StockTwits", lr.predict(v.transform(X)))
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tk = AutoTokenizer.from_pretrained("ElKulako/cryptobert"); cb = AutoModelForSequenceClassification.from_pretrained("ElKulako/cryptobert").eval()
id2 = {int(k): v.lower() for k, v in cb.config.id2label.items()}; print("   cryptobert labels:", id2)
L = {"bearish": 0, "bullish": 1, "neutral": 2}; pred = []
with torch.no_grad():
    for i in range(0, len(X), 32):
        b = tk(X[i:i+32], padding=True, truncation=True, max_length=128, return_tensors="pt"); pred += [L[id2[int(k)]] for k in cb(**b).logits.argmax(-1)]
rep("CryptoBERT (riferimento)", pred)
