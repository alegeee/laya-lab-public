"""Upgrade 1 data: Alpaca/Benzinga news per symbol, ~100 items/month (first 50 + last 50 of each month)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, os, time, datetime as dt, requests
H = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
from universe import STOCKS, CRYPTO
def get(p):
    for a in range(6):
        r = requests.get("https://data.alpaca.markets/v1beta1/news", headers=H, params=p, timeout=30)
        if r.status_code == 429: time.sleep(15 * (a + 1)); continue
        r.raise_for_status(); return r.json().get("news", [])
    return []
out, seen = [], set()
months = [(y, m) for y in range(2021, 2027) for m in range(1, 13) if (y, m) <= (2026, 9)]
for sym in STOCKS + CRYPTO:
    n0 = len(out)
    for y, m in months:
        s = dt.date(y, m, 1); e = dt.date(y + (m == 12), m % 12 + 1, 1)
        for order in ("asc", "desc"):
            for it in get({"symbols": sym, "start": f"{s}T00:00:00Z", "end": f"{e}T00:00:00Z", "limit": 50, "sort": order}):
                if it["id"] in seen: continue
                seen.add(it["id"])
                out.append({"id": it["id"], "t": it["created_at"], "sym": sym, "syms": it.get("symbols", []),
                            "headline": it.get("headline", ""), "summary": it.get("summary", ""), "source": it.get("source", "")})
            time.sleep(0.32)   # stay under 200 req/min
    print(sym, len(out) - n0, flush=True)
json.dump(out, open("data/news_raw.json", "w")); print("TOTAL", len(out))
