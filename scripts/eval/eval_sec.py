"""laya-sec v1 gate. --baseline-only: TF-IDF+LR and original Laya only (before training).
Full: <weights> <meta> [--write-threshold] -> every gate item, results/results_sec_v1.txt.
The Italian set (datasets/it_sec_test.json) is not distributed: if missing it is skipped with its gate items, and the threshold is not written."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import json, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from datasets import load_dataset
from lab import load, logits
from tasks import QUESTIONS
import sec_data as sd, sec_eval as se
A = sys.argv[1:]; BASE = A[:1] == ["--baseline-only"]; POS = [x for x in A if not x.startswith("--")]
if not BASE and len(POS) < 2: sys.exit("usage: eval_sec.py --baseline-only | eval_sec.py WEIGHTS META [--write-threshold]")
tr, cal, te = (json.load(open(sd.SEC_DIR / f"{k}.json")) for k in ("train", "cal", "test"))
IT_P = _R / "datasets" / "it_sec_test.json"
IT = [{"text": sd.prepare(r["text_it"]), "y": r["y"], "source": r["source"]} for r in json.load(open(IT_P))] if IT_P.exists() else None
SETS = {"test_en": te, "test_en_sms": [r for r in te if r["source"] == "sms"], "test_en_email": [r for r in te if r["source"] == "email"], **({"italian": IT} if IT else {})}
L = []; say = lambda s="": (print(s, flush=True), L.append(s))
yv = lambda rs: np.array([r["y"] for r in rs])
# 1. trivial baseline
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); lr = LogisticRegression(max_iter=2000, C=4.0)
lr.fit(vec.fit_transform([r["text"] for r in tr]), yv(tr))
P = {"tfidf": {s: lr.predict_proba(vec.transform([r["text"] for r in rs]))[:, 1] for s, rs in SETS.items()}}
P["tfidf"]["cal"] = lr.predict_proba(vec.transform([r["text"] for r in cal]))[:, 1]
# 2. Laya models
def laya_probs(weights, T):
    cfg, tok, m = load(str(_R / "laya" / "multilingual"), weights); m.eval(); q = QUESTIONS["message"]; out = {}
    for s, rs in list(SETS.items()) + [("cal", cal)]:
        out[s] = torch.softmax(logits(m, tok, cfg, [r["text"] for r in rs], q)[:, :2] / T, -1)[:, 1].numpy()
    sst = [(x["sentence"], x["label"]) for x in load_dataset("stanfordnlp/sst2")["validation"]]
    out["sst2_acc"] = float(  # argmax: the temperature does not change the accuracy
        (logits(m, tok, cfg, [x for x, _ in sst], QUESTIONS["sst2"])[:, :2].argmax(1).numpy() == np.array([y for _, y in sst])).mean())
    del m; torch.mps.empty_cache(); return out
T_all = {}
P["laya_original"] = laya_probs(None, 1.0)
if not BASE:
    W, META = POS[0], POS[1]; meta = json.load(open(META)); T_all = meta["temperature"]
    P["laya_sec"] = laya_probs(W, T_all["message"])
# 3. report
gate = {}
say(f"{'model':16s} {'set':14s} {'n':>5s} {'acc':>6s} {'macroF1':>8s} {'thresh':>7s} {'false al.':>10s} {'recall':>6s} {'ECE':>6s}")
for name, pr in P.items():
    th = se.threshold_for_fpr(pr["cal"], yv(cal), 0.02)
    for s, rs in SETS.items():
        y, p = yv(rs), pr[s]; r = se.rates(p, y, th); f1 = se.macro_f1((p >= 0.5).astype(int), y)
        say(f"{name:16s} {s:14s} {len(y):5d} {((p >= 0.5) == y).mean():6.3f} {f1:8.3f} {th:7.3f} {r['false_alarms']:10.3f} {r['recall']:6.3f} {se.ece(p, y):6.3f}")
        gate[(name, s)] = {"acc": float(((p >= 0.5) == y).mean()), "f1": f1, "th": th, **r}
for name in P:
    if "sst2_acc" in P[name]: say(f"SST-2 {name}: {P[name]['sst2_acc']:.4f}")
if not BASE:
    g = lambda n, s, k: gate[(n, s)][k]
    checks = {
        "1 beats TF-IDF (macro-F1 EN test)": g("laya_sec", "test_en", "f1") > g("tfidf", "test_en", "f1"),
        "1 beats the original Laya (macro-F1 EN test)": g("laya_sec", "test_en", "f1") > g("laya_original", "test_en", "f1"),
    }
    if IT: checks.update({
        "2 Italian >= 85%": g("laya_sec", "italian", "acc") >= 0.85,
        "2 Italian better than the original Laya": g("laya_sec", "italian", "acc") > g("laya_original", "italian", "acc"),
    })
    checks.update({
        "3 false alarms on EN test <= 2% (threshold from cal)": g("laya_sec", "test_en", "false_alarms") <= 0.02,
        "4 SST-2 not below the original Laya": P["laya_sec"]["sst2_acc"] >= P["laya_original"]["sst2_acc"],
    })
    tr_tok = [r["text"] for r in tr]; grp = sd.dup_groups(tr_tok + [r["text"] for r in te]); a = set(grp[:len(tr_tok)])
    leaks = sum(x in a for x in grp[len(tr_tok):]); checks["5 no test/train near duplicates"] = leaks == 0
    say(); [say(f"[{'OK' if v else 'NO'}] {k}") for k, v in checks.items()]
    say(f"6 ECE EN test {se.ece(P['laya_sec']['test_en'], yv(te)):.3f}" + (f", Italian {se.ece(P['laya_sec']['italian'], yv(IT)):.3f}" if IT else "") + " (reported)")
    say("7 blind review: scripts/eval/export_preds_sec.py")
    say(f"VERDICT: {'NOT PROMOTED' if not all(checks.values()) else 'PROMOTABLE after the blind review' if IT else 'INCOMPLETE (Italian test missing)'}")
    if "--write-threshold" in A and IT and all(checks.values()):
        meta["threshold"] = {"message": gate[("laya_sec", "test_en")]["th"]}; json.dump(meta, open(META, "w"), indent=2); say(f"threshold written to {META}")
out = _R / "results" / ("results_sec_baseline.txt" if BASE else "results_sec_v1.txt"); out.write_text("\n".join(L) + "\n"); print("written", out)
