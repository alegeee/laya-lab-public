"""Build the 'official event' dataset from 8-K filings: label = official SEC item code, text = press release (EX-99.1)
lead or the filing body WITH the official item titles removed (they would leak the label). Balanced sample, <10 req/s."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import html, json, os, random, re, time, requests
UA = {"User-Agent": os.environ["SEC_USER_AGENT"], "Accept-Encoding": "gzip, deflate"}
PRIORITY = [("1.03", "bankruptcy"), ("2.01", "acquisition_completed"), ("1.05", "cyber_incident"), ("3.02", "equity_sale"),
            ("2.05", "restructuring"), ("1.02", "agreement_terminated"), ("2.02", "earnings_release"), ("5.02", "management_change"),
            ("1.01", "material_agreement"), ("2.03", "new_debt"), ("5.07", "shareholder_vote"), ("5.03", "bylaws_change"),
            ("8.01", "other"), ("7.01", "other")]
ITEM_TITLES = r"(item\s*\d\.\d\d\.?|results of operations and financial condition|departure of directors|election of directors|appointment of certain officers|compensatory arrangements|entry into a material definitive agreement|termination of a material definitive agreement|creation of a direct financial obligation|submission of matters to a vote of security holders|amendments to articles of incorporation or bylaws|completion of acquisition or disposition of assets|unregistered sales of equity securities|costs associated with exit or disposal activities|bankruptcy or receivership|material cybersecurity incidents|regulation fd disclosure|other events|financial statements and exhibits)"
def label(items):
    it = set(items.split(","))
    for code, name in PRIORITY:
        if code in it: return name
def get(url, as_json=False):
    for a in range(5):
        r = requests.get(url, headers=UA, timeout=30); time.sleep(0.13)
        if r.status_code in (429, 503): time.sleep(5 * (a + 1)); continue
        if r.status_code == 404: return None
        r.raise_for_status(); return r.json() if as_json else r.text
def clean(h):
    h = re.sub(r"(?is)<(script|style).*?</\1>", " ", h); h = re.sub(r"(?s)<[^>]+>", " ", h); h = html.unescape(h)
    return re.sub(r"\s+", " ", h).strip()
def body_text(t):
    m = re.search(r"(?i)item\s*\d\.\d\d", t); t = t[m.start():] if m else t
    t = re.split(r"(?i)signatures?\s*pursuant to the requirements", t)[0]
    t = re.sub(r"(?i)item\s*9\.01.*", " ", t); t = re.sub("(?i)" + ITEM_TITLES, " ", t)
    return re.sub(r"\s+", " ", t).strip()
M = json.load(open("data/edgar_8k_meta.json")); rng = random.Random(0); rng.shuffle(M)
by = {}
for m in M:
    l = label(m["items"])
    if l: by.setdefault(l, []).append(m)
rows, cap = [], 700
for l, ms in by.items():
    got = 0
    for m in ms:
        if got >= cap: break
        cik, acc = str(int(m["cik"])), m["accession"].replace("-", "")
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/"
        idx = get(base + "index.json", as_json=True)
        if not idx: continue
        names = [f["name"] for f in idx["directory"]["item"]]
        ex = [n for n in names if re.search(r"(?i)ex-?99[._-]?0?1|ex991|ex99-1|ex99\.htm", n) and n.lower().endswith((".htm", ".html", ".txt"))]
        text, src = "", ""
        if ex:
            d = get(base + ex[0]); text = clean(d or "")[:1500]; src = "ex99"
            text = re.sub(r"(?i)^.{0,40}exhibit\s*99\.?1\s*", "", text)
        if len(text) < 80:
            d = get(base + m["primary"]); text = body_text(clean(d or ""))[:1500]; src = "body"
        if len(text) < 80: continue
        rows.append({"ticker": m["ticker"], "accepted": m["accepted"], "items": m["items"], "label": l, "src": src, "text": text[:900]}); got += 1
    print(l, got, flush=True)
json.dump(rows, open("data/edgar_events.json", "w")); print("TOTAL", len(rows))
