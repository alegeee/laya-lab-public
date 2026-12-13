"""5-minute bars for the news universe (stocks: SIP incl. extended hours; crypto: 24/7)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, os, time, requests
from universe import STOCKS, CRYPTO
H = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
def pages(url, params, key):
    out, tok = [], None
    while True:
        p = dict(params, **({"page_token": tok} if tok else {}))
        r = requests.get(url, headers=H, params=p, timeout=60)
        if r.status_code == 429: time.sleep(20); continue
        r.raise_for_status(); j = r.json(); b = j["bars"]
        out += (b.get(key, []) if isinstance(b, dict) else b) or []
        tok = j.get("next_page_token"); time.sleep(0.35)
        if not tok: return out
def stock(s):
    b = pages(f"https://data.alpaca.markets/v2/stocks/{s}/bars", {"timeframe": "5Min", "start": "2021-01-01T00:00:00Z", "end": "2026-09-26T00:00:00Z", "limit": 10000, "feed": "sip", "adjustment": "all"}, None)
    json.dump([[x["t"], x["o"], x["c"]] for x in b], open(f"data/bars_{s}.json", "w")); print(s, len(b), flush=True)
def crypto(s):
    sym = s[:-3] + "/USD"
    b = pages("https://data.alpaca.markets/v1beta3/crypto/us/bars", {"symbols": sym, "timeframe": "5Min", "start": "2022-01-01T00:00:00Z", "end": "2026-09-26T00:00:00Z", "limit": 10000}, sym)
    json.dump([[x["t"], x["o"], x["c"]] for x in b], open(f"data/bars_{s}.json", "w")); print(s, len(b), flush=True)
if __name__ == "__main__":
    import os.path
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(stock, s) for s in STOCKS] + [(crypto, s) for s in CRYPTO]
    jobs = [(f, s) for f, s in jobs if not os.path.exists(f"data/bars_{s}.json")]   # resume: skip finished symbols
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda js: js[0](js[1]), jobs))
    print("BARS DONE")
