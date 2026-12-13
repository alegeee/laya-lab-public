"""laya-reply v1 gate. --baseline-only: majority class, TF-IDF+LR and original Laya (before training).
Full: <weights> <meta> [--write-threshold] [--v2] [--real-cal] -> every gate item, results/results_reply_v1.txt (v2: train_v2/cal_v2, results_reply_v2.txt).
Optional sets, not distributed: datasets/it_reply_test.json and your own labelled mail (LAYA_PRIVATE_DIR/reply/real_test.json, see
scripts/data/make_reply_real.py). Missing sets are skipped with their gate items, and then the threshold is not written."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import json, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from datasets import load_dataset
from lab import load, logits
from tasks import QUESTIONS
import reply_data as rd, reply_eval as rv, sec_data as sd, sec_eval as se
A = sys.argv[1:]; BASE = A[:1] == ["--baseline-only"]; V2 = "--v2" in A; RCAL = "--real-cal" in A; POS = [x for x in A if not x.startswith("--")]
if not BASE and len(POS) < 2: sys.exit("usage: eval_reply.py --baseline-only | eval_reply.py WEIGHTS META [--write-threshold] [--v2] [--real-cal]")
tr, cal, te = (json.load(open(rd.REPLY_DIR / f"{k}.json")) for k in (("train_v2", "cal_v2", "test") if V2 else ("train", "cal", "test")))
IT_P = _R / "datasets" / "it_reply_test.json"
IT = [{"text": sd.prepare(r["text_it"]), "y": r["y"]} for r in json.load(open(IT_P))] if IT_P.exists() else None
REAL_P = rd.KEYS_DIR / "real_test.json"
REAL = [{"text": sd.prepare(r["text"]), "y": r["y"], "channel": r["channel"]} for r in json.load(open(REAL_P))] if REAL_P.exists() else None
RC_P = rd.KEYS_DIR / "real_cal.json"  # --real-cal: threshold for the real sets fitted on a second sample of the user's mail (disjoint from the test)
if RCAL and not (RC_P.exists() and REAL): sys.exit(f"missing {RC_P} or {REAL_P}: see make_reply_real.py")
RC = [{"text": sd.prepare(r["text"]), "y": r["y"]} for r in json.load(open(RC_P))] if RCAL else None
CALS = [("cal", cal)] + ([("real_cal", RC)] if RC else [])
SETS = {"test_en": te, **({"italian": IT} if IT else {})}
if REAL:
    SETS["private"] = REAL
    for c in ("email", "chat"):
        if any(r["channel"] == c for r in REAL): SETS[f"private_{c}"] = [r for r in REAL if r["channel"] == c]
L = []; say = lambda s="": (print(s, flush=True), L.append(s))
yv = lambda rs: np.array([r["y"] for r in rs])
MAJ = int(yv(tr).mean() >= 0.5)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); lr = LogisticRegression(max_iter=2000, C=4.0)
lr.fit(vec.fit_transform([r["text"] for r in tr]), yv(tr))
P = {"tfidf": {s: lr.predict_proba(vec.transform([r["text"] for r in rs]))[:, 1] for s, rs in list(SETS.items()) + CALS}}
def laya_probs(weights, T):
    cfg, tok, m = load(str(_R / "laya" / "multilingual"), weights); m.eval(); q = QUESTIONS["reply"]; out = {}
    for s, rs in list(SETS.items()) + CALS:
        out[s] = torch.softmax(logits(m, tok, cfg, [r["text"] for r in rs], q)[:, :2] / T, -1)[:, 1].numpy()
    sst = [(x["sentence"], x["label"]) for x in load_dataset("stanfordnlp/sst2")["validation"]]
    out["sst2_acc"] = float((logits(m, tok, cfg, [x for x, _ in sst], QUESTIONS["sst2"])[:, :2].argmax(1).numpy() == np.array([y for _, y in sst])).mean())
    del m; torch.mps.empty_cache(); return out
P["laya_original"] = laya_probs(None, 1.0)
if not BASE:
    W, META = POS[0], POS[1]; meta = json.load(open(META)); P["laya_reply"] = laya_probs(W, meta["temperature"]["reply"])
gate = {}
say(f"{'model':16s} {'set':12s} {'n':>5s} {'thresh':>7s} {'macroF1':>8s} {'recall':>6s} {'precis.':>8s} {'ECE':>6s}")
for s, rs in SETS.items():
    y = yv(rs); f1 = se.macro_f1(np.full(len(y), MAJ), y); gate[("majority", s)] = {"f1": f1}
    say(f"{'majority':16s} {s:12s} {len(y):5d} {'-':>7s} {f1:8.3f}")
for name, pr in P.items():
    th0 = rv.threshold_for_recall(pr["cal"], yv(cal), 0.9)
    thr = rv.threshold_for_recall(pr["real_cal"], yv(RC), 0.9) if RC else th0
    for s, rs in SETS.items():
        th = thr if s.startswith("private") else th0
        y, p = yv(rs), pr[s]; r = se.rates(p, y, th); f1 = se.macro_f1((p >= th).astype(int), y)
        say(f"{name:16s} {s:12s} {len(y):5d} {th:7.3f} {f1:8.3f} {r['recall']:6.3f} {r['precision']:8.3f} {se.ece(p, y):6.3f}")
        gate[(name, s)] = {"f1": f1, "th": th, "ece": se.ece(p, y), **r}
for name in P:
    if "sst2_acc" in P[name]: say(f"SST-2 {name}: {P[name]['sst2_acc']:.4f}")
if not BASE:
    g = lambda n, s, k="f1": gate[(n, s)][k]
    grp = sd.dup_groups([r["text"] for r in tr] + [r["text"] for r in te]); a = set(grp[:len(tr)]); leaks = sum(x in a for x in grp[len(tr):])
    shared = len({r["group"] for r in tr} & {r["group"] for r in te})
    checks = {}
    checks.update({
        "1 beats majority and TF-IDF (macro-F1 EN test)": g("laya_reply", "test_en") > max(g("majority", "test_en"), g("tfidf", "test_en")),
    })
    if REAL: checks.update({
        "1 beats majority and TF-IDF (macro-F1 private test)": g("laya_reply", "private") > max(g("majority", "private"), g("tfidf", "private")),
        "2 private test: macro-F1 >= 0.70": g("laya_reply", "private") >= 0.70,
        "2 private test: recall >= 80% of needs_reply": g("laya_reply", "private", "recall") >= 0.80,
    })
    if IT: checks.update({
        "3 Italian at most 5 points below the EN test": g("laya_reply", "italian") >= g("laya_reply", "test_en") - 0.05,
    })
    checks.update({
        "4 SST-2 not below the original Laya": P["laya_reply"]["sst2_acc"] >= P["laya_original"]["sst2_acc"],
        "5 ECE on EN test <= 0.05": g("laya_reply", "test_en", "ece") <= 0.05,
        "6 no test/train near duplicates": leaks == 0,
        "6 no conversation shared by test and train": shared == 0,
    })
    full = bool(IT and REAL)
    say(); [say(f"[{'OK' if v else 'NO'}] {k}") for k, v in checks.items()]
    say("7 blind review: scripts/eval/export_preds_reply.py")
    say(f"VERDICT: {'NOT PROMOTED' if not all(checks.values()) else 'PROMOTABLE after the blind review' if full else 'INCOMPLETE (optional sets missing)'}")
    if "--write-threshold" in A and full and all(checks.values()):
        meta["threshold"] = {"reply": gate[("laya_reply", "private" if RC else "test_en")]["th"]}
        if RC: meta["threshold"]["reply_enron"] = gate[("laya_reply", "test_en")]["th"]
        json.dump(meta, open(META, "w"), indent=2); say(f"threshold written to {META}")
out = _R / "results" / ("results_reply_baseline.txt" if BASE else ("results_reply_v2" if V2 else "results_reply_v1") + ("_realcal" if RC else "") + ".txt"); out.write_text("\n".join(L) + "\n"); print("written", out)
