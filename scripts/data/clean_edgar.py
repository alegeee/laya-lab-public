"""Remove every leftover of the official 8-K item titles (they give away the label) from data/edgar_events.json."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, re, collections
R = json.load(open("data/edgar_events.json"))
MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
FRAG = r"(?i)(certain officers|election of directors|compensatory arrangements|off-balance sheet arrangement|direct financial obligation|material definitive agreement|vote of security holders|articles of incorporation|bylaws; change in fiscal year|results of operations|financial condition|disposition of assets|unregistered sales|exit or disposal|receivership|cybersecurity incident|regulation fd|other events)"
def fix(r):
    t = r["text"]
    if r["src"] == "body":
        m = re.search(r"\bOn\s+(or about\s+)?" + MONTH + r"\s+\d{1,2},\s+\d{4}", t)
        if m and m.start() < 500: t = t[m.start():]
        else:
            m = re.search(r"\b(The|As|In|Effective|Pursuant|At)\s+[a-z]", t)
            t = t[m.start():] if m and m.start() < 300 else re.sub(FRAG, " ", t)
    else:
        t = re.sub(r"(?i)^.*?exhibit\s*99\.?1\s*", "", t[:400]) + t[400:] if re.search(r"(?i)exhibit\s*99", t[:400]) else t
        t = re.sub(r"(?i)\b(ex-?99\.?\d?|\S+\.htm)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()
out = []
for r in R:
    t = fix(r)
    if len(t) >= 80: out.append(dict(r, text=t[:900]))
leak = collections.Counter(r["label"] for r in out if re.search(r"(?i)item\s*\d\.\d\d|" + FRAG[4:], r["text"][:200]))
json.dump(out, open("data/edgar_events_clean.json", "w"))
print("tenuti", len(out), "di", len(R), "| title fragments in the first 200 characters:", dict(leak))
for l in ("management_change", "new_debt", "earnings_release"):
    x = next(r for r in out if r["label"] == l and r["src"] == "body"); print(f"[{l}] {x['text'][:170]}")
