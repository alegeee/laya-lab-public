"""Crypto data round 2: ALL Alpaca/Benzinga news 2022-01..2026-09 for 6 coins + 5-min bars for the new coins."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, os, time, requests
from concurrent.futures import ThreadPoolExecutor
H = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
COINS = ["BTCUSD", "ETHUSD", "SOLUSD", "DOGEUSD", "XRPUSD", "SHIBUSD"]
def get(url, p):
    for a in range(8):
        r = requests.get(url, headers=H, params=p, timeout=60)
        if r.status_code == 429: time.sleep(10 * (a + 1)); continue
        r.raise_for_status(); return r.json()
    raise RuntimeError("rate limited")
def news(sym):
    out, tok = [], None
    while True:
        p = {"symbols": sym, "start": "2022-01-01T00:00:00Z", "end": "2026-09-26T00:00:00Z", "limit": 50, "sort": "asc"}
        if tok: p["page_token"] = tok
        j = get("https://data.alpaca.markets/v1beta1/news", p); time.sleep(0.4)
        out += [{"id": n["id"], "t": n["created_at"], "sym": sym, "syms": n.get("symbols", []), "headline": n.get("headline", ""),
                 "summary": n.get("summary", ""), "source": n.get("source", "")} for n in j.get("news", [])]
        tok = j.get("next_page_token")
        if not tok: break
    print("news", sym, len(out), flush=True); return out
def bars(sym):
    if os.path.exists(f"data/bars_{sym}.json"): return
    pair = sym[:-3] + "/USD"; out, tok = [], None
    while True:
        p = {"symbols": pair, "timeframe": "5Min", "start": "2022-01-01T00:00:00Z", "end": "2026-09-26T00:00:00Z", "limit": 10000}
        if tok: p["page_token"] = tok
        j = get("https://data.alpaca.markets/v1beta3/crypto/us/bars", p); time.sleep(0.4)
        out += j["bars"].get(pair, []); tok = j.get("next_page_token")
        if not tok: break
    json.dump([[x["t"], x["o"], x["c"]] for x in out], open(f"data/bars_{sym}.json", "w")); print("bars", sym, len(out), flush=True)
with ThreadPoolExecutor(3) as ex:
    all_news = [n for part in ex.map(news, COINS) for n in part]
json.dump(all_news, open("data/news_crypto.json", "w")); print("NEWS TOTAL", len(all_news), flush=True)
with ThreadPoolExecutor(4) as ex: list(ex.map(bars, COINS))
print("CRYPTO DONE")
