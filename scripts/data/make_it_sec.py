"""Italian test for laya-sec. 'draft': 150 test items (75 legitimate, 75 suspicious; 60 SMS, 90 email) -> datasets/sec/it_review.csv
(EN text, empty Italian column). 'import': the reviewed CSV -> datasets/it_sec_test.json (committed).
Paths can be overridden with IT_SEC_CSV, IT_SEC_OUT, IT_SEC_TESTJSON (used by the tests)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import csv, json, os, random
import sec_data as sd
import review_csv as rc
CSV = pathlib.Path(os.environ.get("IT_SEC_CSV") or sd.SEC_DIR / "it_review.csv")
OUT = pathlib.Path(os.environ.get("IT_SEC_OUT") or _R / "datasets" / "it_sec_test.json")
TESTJSON = pathlib.Path(os.environ.get("IT_SEC_TESTJSON") or sd.SEC_DIR / "test.json")
COLS = ["id", "source", "y", "text_en", "text_it"]
STRATA = {("sms", 0): 30, ("sms", 1): 30, ("email", 0): 45, ("email", 1): 45}


def draft():
    with open(TESTJSON, encoding="utf-8") as f: te = json.load(f)
    rng = random.Random(7); pick = []
    for src, n in (("sms", 30), ("email", 45)):
        for y in (0, 1):
            pool = [i for i, r in enumerate(te) if r["source"] == src and r["y"] == y and len(r["text"]) <= 600]; pick += rng.sample(pool, n)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(COLS)
        for i in pick: w.writerow([i, te[i]["source"], te[i]["y"], te[i]["text"], ""])
    print("written", CSV, len(pick))


def check(rows, te):
    """Return (list of errors, list of clean records)."""
    errs, recs, seen = [], [], set()
    bad = lambda msg, ids: errs.append(f"{msg}: {sorted(ids, key=str)[:20]}") if ids else None
    badnum, mism_src, mism_y, mism_en, blank, moji, dup, rng_ = [], [], [], [], [], [], [], []
    for r in rows:
        try: i, y = int(float(r["id"])), int(float(r["y"]))
        except ValueError: badnum.append(r["id"]); continue
        if i in seen: dup.append(i)
        seen.add(i)
        if not 0 <= i < len(te): rng_.append(i); continue
        if te[i]["source"] != r["source"].strip(): mism_src.append(i)
        if te[i]["y"] != y: mism_y.append(i)
        if te[i]["text"] != r["text_en"]: mism_en.append(i)
        it = r["text_it"].strip()
        if not it: blank.append(i)
        if any(m in it for m in rc.MOJIBAKE): moji.append(i)
        recs.append({"id": i, "source": r["source"].strip(), "y": y, "text_it": it})
    if len(rows) != 150: errs.append(f"exactly 150 rows are required, found {len(rows)}")
    bad("non-numeric id or label", badnum); bad("duplicate ids", dup); bad("ids outside the test set", rng_)
    bad("source changed", mism_src); bad("label y changed", mism_y); bad("text_en changed", mism_en)
    bad("missing translation (empty text_it)", blank); bad("garbled characters (wrong encoding) in text_it", moji)
    cnt = {}
    for r in recs: cnt[(r["source"], r["y"])] = cnt.get((r["source"], r["y"]), 0) + 1
    if cnt != STRATA: errs.append(f"wrong counts per stratum {sorted(cnt.items())}, expected {sorted(STRATA.items())}")
    return errs, recs


def do_import():
    with open(TESTJSON, encoding="utf-8") as f: te = json.load(f)
    recs = rc.load(CSV, COLS, lambda rows: check(rows, te))
    with open(OUT, "w", encoding="utf-8") as f: f.write(json.dumps(recs, ensure_ascii=False, indent=1))
    print("written", OUT, len(recs))


if __name__ == "__main__":
    modes = {"draft": draft, "import": do_import}
    if len(sys.argv) < 2 or sys.argv[1] not in modes: sys.exit("usage: make_it_sec.py draft|import")
    modes[sys.argv[1]]()
