"""Italian test for laya-reply. 'draft': 150 test items (75 needs_reply, 75 no_reply by the Enron proxy label), contacts masked
-> datasets/reply/it_review.csv (EN text, empty Italian column, 'label' prefilled yes/no from the proxy).
An LLM translates, a person reviews translation AND label. 'import': the reviewed CSV -> datasets/it_reply_test.json (committed).
Paths can be overridden with IT_REPLY_CSV, IT_REPLY_OUT, IT_REPLY_TESTJSON (used by the tests)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import csv, json, os, random
import reply_data as rd, review_csv as rc
CSV = pathlib.Path(os.environ.get("IT_REPLY_CSV") or rd.REPLY_DIR / "it_review.csv")
OUT = pathlib.Path(os.environ.get("IT_REPLY_OUT") or _R / "datasets" / "it_reply_test.json")
TESTJSON = pathlib.Path(os.environ.get("IT_REPLY_TESTJSON") or rd.REPLY_DIR / "test.json")
COLS = ["id", "y_proxy", "text_en", "text_it", "label"]
YES, NO = {"yes", "y", "sì", "si"}, {"no", "n"}

def draft():
    te = json.load(open(TESTJSON, encoding="utf-8")); rng = random.Random(7); pick = []
    for y in (1, 0): pick += rng.sample([i for i, r in enumerate(te) if r["y"] == y and len(r["text"]) <= 600], 75)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(COLS)
        for i in pick: w.writerow([i, te[i]["y"], rc.mask(te[i]["text"]), "", "yes" if te[i]["y"] else "no"])
    print("written", CSV, len(pick))

def check(rows, te):
    errs, recs, seen = [], [], set()
    bad = lambda msg, ids: errs.append(f"{msg}: {sorted(ids, key=str)[:20]}") if ids else None
    badnum, dup, rng_, mism_y, mism_en, blank, moji, lab = [], [], [], [], [], [], [], []
    for r in rows:
        try: i, yp = int(float(r["id"])), int(float(r["y_proxy"]))
        except ValueError: badnum.append(r["id"]); continue
        if i in seen: dup.append(i)
        seen.add(i)
        if not 0 <= i < len(te): rng_.append(i); continue
        if te[i]["y"] != yp: mism_y.append(i)
        if rc.mask(te[i]["text"]) != r["text_en"]: mism_en.append(i)
        it = r["text_it"].strip(); a = r["label"].strip().lower()
        if not it: blank.append(i)
        if any(m in it for m in rc.MOJIBAKE): moji.append(i)
        if a not in YES | NO: lab.append(i); continue
        recs.append({"id": i, "y": int(a in YES), "y_proxy": yp, "text_it": rc.mask(it)})
    if len(rows) != 150: errs.append(f"exactly 150 rows are required, found {len(rows)}")
    bad("non-numeric id or y_proxy", badnum); bad("duplicate ids", dup); bad("ids outside the test set", rng_)
    bad("y_proxy changed", mism_y); bad("text_en changed", mism_en); bad("missing translation (empty text_it)", blank)
    bad("garbled characters (wrong encoding) in text_it", moji); bad("invalid label (write yes or no)", lab)
    return errs, recs

def do_import():
    te = json.load(open(TESTJSON, encoding="utf-8"))
    recs = rc.load(CSV, COLS, lambda rows: check(rows, te))
    with open(OUT, "w", encoding="utf-8") as f: f.write(json.dumps(recs, ensure_ascii=False, indent=1))
    print("written", OUT, len(recs), "| labels changed by the reviewer:", sum(r["y"] != r["y_proxy"] for r in recs))

if __name__ == "__main__":
    modes = {"draft": draft, "import": do_import}
    if len(sys.argv) < 2 or sys.argv[1] not in modes: sys.exit("usage: make_it_reply.py draft|import")
    modes[sys.argv[1]]()
