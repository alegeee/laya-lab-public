"""Upgrade 1, off-hours news (stocks): move from the last trade BEFORE the news to 10:00 ET of the next session
(open + 30 min), relative to the normal move from that time of day to the next 10:00 (baseline: 2021-2024 only)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, bisect, math, statistics, collections, datetime as dt
from zoneinfo import ZoneInfo
from universe import STOCKS
from event_rules import event_label
NY = ZoneInfo("America/New_York"); CUT = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc); CAL_FROM = dt.datetime(2024, 7, 1, tzinfo=dt.timezone.utc)
iso = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
def slot(t): l = t.astimezone(NY); return l.hour * 2 + l.minute // 30
def in_rth(t): l = t.astimezone(NY); m = l.hour * 60 + l.minute; return l.weekday() < 5 and 570 <= m < 960
news = [n for n in json.load(open("data/news_raw.json")) if n["sym"] in STOCKS]
by_sym = collections.defaultdict(list)
for n in news: by_sym[n["sym"]].append(n)
rows, stats = [], collections.Counter()
for sym in STOCKS:
    bars = json.load(open(f"data/bars_{sym}.json")); T = [iso(b[0]) for b in bars]
    ten = [i for i, t in enumerate(T) if (lambda l: l.hour == 9 and l.minute == 55)(t.astimezone(NY))]   # bar 9:55-10:00
    tenT = [T[i] for i in ten]
    def exit_after(t):  # close of the first 9:55 bar strictly after t, if it is within 4 days (skips long gaps)
        j = bisect.bisect_right(tenT, t)
        return (ten[j], tenT[j]) if j < len(ten) and tenT[j] - t < dt.timedelta(days=4) else (None, None)
    base = collections.defaultdict(list)
    for i in range(0, len(T), 4):                       # baseline: random off-hours moments in the train period
        if T[i] >= CUT or in_rth(T[i]): continue
        j, _ = exit_after(T[i])
        if j is not None: base[slot(T[i])].append(abs(math.log(bars[j][2] / bars[i][2])))
    typ = {k: statistics.median(v) for k, v in base.items() if len(v) > 50}
    # previous regular session realized range as a volatility state (known before the news)
    for n in by_sym[sym]:
        t = iso(n["t"])
        if len(n["syms"]) > 3: stats["roundup"] += 1; continue
        if in_rth(t): stats["in_orario"] += 1; continue
        i = bisect.bisect_left(T, t) - 1                 # last bar that STARTED before the news
        if i < 0 or t - T[i] > dt.timedelta(hours=72): stats["no_prezzo"] += 1; continue
        j, tj = exit_after(t)
        k = slot(T[i])
        if j is None or k not in typ or typ[k] == 0: stats["no_uscita"] += 1; continue
        r = math.log(bars[j][2] / bars[i][2]); ratio = abs(r) / typ[k]; y = 0 if ratio < 1 else 1 if ratio < 2 else 2
        text = n["headline"] + (". " + n["summary"] if n["summary"] and n["summary"] != n["headline"] else "")
        split = "test" if t >= CUT else "cal" if t >= CAL_FROM else "train"
        rows.append({"sym": sym, "t": n["t"], "text": text[:600], "y": y, "ratio": round(ratio, 3), "ret": round(r, 5),
                     "split": split, "event": event_label(n["headline"]), "exit": tj.isoformat()})
        stats["ok"] += 1
json.dump(rows, open("data/moves_offhours.json", "w")); print(dict(stats))
for s in ("train", "cal", "test"):
    ys = [r["y"] for r in rows if r["split"] == s]; print(s, len(ys), "small/medium/large:", [round(ys.count(k) / len(ys), 3) for k in range(3)])
