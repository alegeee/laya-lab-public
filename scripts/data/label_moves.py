"""Upgrade 1 labels: size of the price move in the 60 min AFTER each news item, relative to that symbol's normal
60-min move at that time of day (baseline from 2021-2024 only). Classes: 0 small (<1x), 1 medium (1-2x), 2 large (>=2x)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, bisect, math, statistics, collections, datetime as dt
from zoneinfo import ZoneInfo
from universe import STOCKS, CRYPTO
NY = ZoneInfo("America/New_York"); H60 = dt.timedelta(minutes=60); CUT = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)
CAL_FROM = dt.datetime(2024, 7, 1, tzinfo=dt.timezone.utc)
iso = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
def slot(t): l = t.astimezone(NY); return l.hour * 2 + l.minute // 30
def rth(t): l = t.astimezone(NY); m = l.hour * 60 + l.minute; return l.weekday() < 5 and 570 <= m < 900   # 9:30-15:00
news = json.load(open("data/news_raw.json")); by_sym = collections.defaultdict(list)
for n in news: by_sym[n["sym"]].append(n)
rows, stats = [], collections.Counter()
for sym in STOCKS + CRYPTO:
    bars = json.load(open(f"data/bars_{sym}.json")); T = [iso(b[0]) for b in bars]; crypto = sym in CRYPTO
    def window(i):  # entry = open of bar i, exit = close of the bar that ends 60 min later; None if gap
        j = bisect.bisect_left(T, T[i] + H60 - dt.timedelta(minutes=5))
        if j >= len(T) or T[j] != T[i] + H60 - dt.timedelta(minutes=5): return None
        return math.log(bars[j][2] / bars[i][1])
    base = collections.defaultdict(list)          # normal |60m move| per half-hour slot, TRAIN PERIOD ONLY
    for i in range(0, len(T), 3):
        if T[i] >= CUT or (not crypto and not rth(T[i])): continue
        r = window(i)
        if r is not None: base[slot(T[i])].append(abs(r))
    typ = {k: statistics.median(v) for k, v in base.items() if len(v) > 50}
    for n in by_sym[sym]:
        t = iso(n["t"])
        if len(n["syms"]) > 3: stats["roundup"] += 1; continue
        if not crypto and not rth(t): stats["fuori_orario"] += 1; continue
        i = bisect.bisect_left(T, t)                # first bar starting at/after the news: no look-ahead
        if i >= len(T) or T[i] - t > dt.timedelta(minutes=10): stats["no_bar"] += 1; continue
        r = window(i); k = slot(T[i])
        ip = bisect.bisect_left(T, T[i] - H60)
        pre = window(ip) if ip < i and T[ip] == T[i] - H60 else None
        kp = slot(T[ip]) if pre is not None else None
        if r is None or k not in typ or typ[k] == 0: stats["gap"] += 1; continue
        ratio = abs(r) / typ[k]; y = 0 if ratio < 1 else 1 if ratio < 2 else 2
        text = n["headline"] + (". " + n["summary"] if n["summary"] and n["summary"] != n["headline"] else "")
        split = "test" if t >= CUT else "cal" if t >= CAL_FROM else "train"
        rows.append({"sym": sym, "t": n["t"], "text": text[:600], "y": y, "ratio": round(ratio, 3), "pre_ratio": (round(abs(pre) / typ[kp], 3) if pre is not None and kp in typ and typ[kp] else None), "ret": round(r, 5), "split": split})
        stats["ok"] += 1
json.dump(rows, open("data/moves.json", "w"))
print(dict(stats))
for s in ("train", "cal", "test"):
    ys = [r["y"] for r in rows if r["split"] == s]; print(s, len(ys), "small/medium/large:", [round(ys.count(k) / len(ys), 3) for k in range(3)])
