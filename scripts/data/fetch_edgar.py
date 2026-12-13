"""SEC EDGAR 8-K metadata (official item codes + acceptance time) for the largest ~300 US companies, 2021-2026.
SEC fair-access rules: identify with SEC_USER_AGENT (from ~/.laya-sec-env), stay under 10 requests/second."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, os, time, requests
UA = {"User-Agent": os.environ["SEC_USER_AGENT"], "Accept-Encoding": "gzip, deflate"}
def get(url):
    for a in range(5):
        r = requests.get(url, headers=UA, timeout=30); time.sleep(0.15)
        if r.status_code in (429, 503): time.sleep(5 * (a + 1)); continue
        r.raise_for_status(); return r.json()
tick = get("https://www.sec.gov/files/company_tickers.json")
companies = [v for _, v in sorted(tick.items(), key=lambda kv: int(kv[0]))][:300]     # file is ordered by size
out = []
for n, c in enumerate(companies):
    cik = f"{int(c['cik_str']):010d}"
    try: s = get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    except Exception as e: print("skip", c["ticker"], e); continue
    f = s["filings"]["recent"]
    for i, form in enumerate(f["form"]):
        if form != "8-K" or f["filingDate"][i] < "2021-01-01": continue
        out.append({"ticker": c["ticker"], "cik": cik, "accession": f["accessionNumber"][i], "accepted": f["acceptanceDateTime"][i],
                    "items": f["items"][i], "primary": f["primaryDocument"][i]})
    if n % 50 == 0: print(n, c["ticker"], len(out), flush=True)
json.dump(out, open("data/edgar_8k_meta.json", "w")); print("TOTAL 8-K", len(out))
