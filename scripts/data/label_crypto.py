"""Crypto move-size labels (60 min after the news, 24/7), with the PREVIOUS hour's volatility in the model input.
Baseline 'normal move' per coin and half-hour slot from 2022-01..2024-06 only (the train period)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, bisect, math, statistics, collections, datetime as dt
COINS = ["BTCUSD", "ETHUSD", "SOLUSD", "DOGEUSD", "XRPUSD", "SHIBUSD"]
H60, B5 = dt.timedelta(minutes=60), dt.timedelta(minutes=5)
CAL_FROM, CUT = "2024-07-01", "2025-01-01"
iso = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
slot = lambda t: t.hour * 2 + t.minute // 30          # UTC half-hour slot (crypto trades 24/7)
def vol_words(x):
    return "calm" if x < 0.7 else "normal" if x < 1.5 else "elevated" if x < 3 else "very high"
def crypto_state(sym, pre, text):
    return f"Coin: {sym}. Last hour volatility: {vol_words(pre)} ({pre:.1f}x normal). News: {text}"
if __name__ == "__main__":
    news = json.load(open("data/news_crypto.json")); by = collections.defaultdict(list)
    for n in news: by[n["sym"]].append(n)
    rows, st = [], collections.Counter()
    for sym in COINS:
        bars = json.load(open(f"data/bars_{sym}.json")); T = [iso(b[0]) for b in bars]
        def win(i):
            j = bisect.bisect_left(T, T[i] + H60 - B5)
            return math.log(bars[j][2] / bars[i][1]) if j < len(T) and T[j] == T[i] + H60 - B5 else None
        base = collections.defaultdict(list)
        for i in range(0, len(T), 3):
            if T[i].isoformat() >= CAL_FROM: break
            r = win(i)
            if r is not None: base[slot(T[i])].append(abs(r))
        typ = {k: statistics.median(v) for k, v in base.items() if len(v) > 50}
        for n in by[sym]:
            if len(n["syms"]) > 3: st["roundup"] += 1; continue
            t = iso(n["t"]); i = bisect.bisect_left(T, t)
            if i >= len(T) or T[i] - t > dt.timedelta(minutes=10): st["no_bar"] += 1; continue
            ip = bisect.bisect_left(T, T[i] - H60)
            r, rp = win(i), (win(ip) if ip < i and T[ip] == T[i] - H60 else None)
            k, kp = slot(T[i]), slot(T[ip]) if ip < len(T) else None
            if r is None or rp is None or not typ.get(k) or not typ.get(kp): st["gap"] += 1; continue
            ratio, pre = abs(r) / typ[k], abs(rp) / typ[kp]
            text = n["headline"] + (". " + n["summary"] if n["summary"] and n["summary"] != n["headline"] else "")
            split = "test" if n["t"] >= CUT else "cal" if n["t"] >= CAL_FROM else "train"
            rows.append({"sym": sym, "t": n["t"], "text": text[:600], "pre": round(pre, 3), "ratio": round(ratio, 3), "ret": round(r, 5),
                         "y": 0 if ratio < 1 else 1 if ratio < 2 else 2, "split": split, "state": crypto_state(sym, pre, text[:600])})
            st["ok"] += 1
    json.dump(rows, open("data/moves_crypto.json", "w")); print(dict(st))
    for s in ("train", "cal", "test"):
        ys = [r["y"] for r in rows if r["split"] == s]; print(s, len(ys), [round(ys.count(k) / max(1, len(ys)), 3) for k in range(3)])
