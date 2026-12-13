"""laya-reply v2: relabel the dubious Enron labels.
'pick':  out-of-fold TF-IDF+LR on train -> 500 no_reply with highest p + 500 needs_reply with lowest p, plus the whole cal;
         shuffled batches datasets/reply/relabel_batch_NN.json ([{key, text}], no Enron label) + relabel_keys.json.
'apply': datasets/reply/relabel_labels_NN.json ({key: "yes"|"no"}) -> agreement with Enron, train_v2.json, cal_v2.json,
         relabel_report.json, kaggle/pkg_reply_v2/mt_data.json (same SST-2/AG News replay as v1).
Everything with texts stays in datasets/reply/ (git-ignored); only counts are printed."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import json, random, numpy as np
import reply_data as rd
N_DUB, BATCH = 500, 150
D = rd.REPLY_DIR

def oof_probs(texts, y, folds=5, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y); idx = np.random.RandomState(seed).permutation(len(texts)); p = np.zeros(len(texts))
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        lr = LogisticRegression(max_iter=2000, C=4.0).fit(vec.fit_transform([texts[i] for i in tr]), y[tr])
        p[te] = lr.predict_proba(vec.transform([texts[i] for i in te]))[:, 1]
    return p

def dubious(p, y, n):
    """indices: n label-0 items with the highest p, n label-1 items with the lowest p."""
    y = np.asarray(y); neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
    return [int(i) for i in neg[np.argsort(-p[neg])][:n]], [int(i) for i in pos[np.argsort(p[pos])][:n]]

def pick():
    tr, cal = (json.load(open(D / f"{k}.json")) for k in ("train", "cal"))
    p = oof_probs([r["text"] for r in tr], [r["y"] for r in tr])
    d0, d1 = dubious(p, [r["y"] for r in tr], N_DUB)
    items = [{"key": f"train:{i}", "text": tr[i]["text"]} for i in d0 + d1] + [{"key": f"cal:{i}", "text": r["text"]} for i, r in enumerate(cal)]
    random.Random(7).shuffle(items)
    for old in D.glob("relabel_batch_*.json"): old.unlink()
    nb = 0
    for b in range(0, len(items), BATCH):
        json.dump(items[b:b + BATCH], open(D / f"relabel_batch_{nb:02d}.json", "w"), ensure_ascii=False); nb += 1
    json.dump({"dub_no": [f"train:{i}" for i in d0], "dub_yes": [f"train:{i}" for i in d1]}, open(D / "relabel_keys.json", "w"))
    print(f"batches {nb} of {BATCH}: dubious {len(d0)}+{len(d1)}, cal {len(cal)}; out-of-fold p of dubious no {p[d0].min():.2f}-{p[d0].max():.2f}, dubious yes {p[d1].min():.2f}-{p[d1].max():.2f}")

def apply():
    tr, cal = (json.load(open(D / f"{k}.json")) for k in ("train", "cal")); keys = json.load(open(D / "relabel_keys.json"))
    lab = {}
    for f in sorted(D.glob("relabel_labels_*.json")): lab.update(json.load(open(f, encoding="utf-8")))
    want = set(keys["dub_no"]) | set(keys["dub_yes"]) | {f"cal:{i}" for i in range(len(cal))}
    if set(lab) != want or set(lab.values()) - {"yes", "no"}:
        sys.exit(f"incomplete labels: missing {len(want - set(lab))}, extra {len(set(lab) - want)}, values {sorted(set(lab.values()))}")
    y = {k: int(v == "yes") for k, v in lab.items()}
    tr2 = [dict(r) for r in tr]; cal2 = [dict(r, y=y[f"cal:{i}"]) for i, r in enumerate(cal)]
    for k in keys["dub_no"] + keys["dub_yes"]: tr2[int(k.split(":")[1])]["y"] = y[k]
    agree = lambda ks, rows: sum(y[k] == rows[int(k.split(":")[1])]["y"] for k in ks)
    ck = [f"cal:{i}" for i in range(len(cal))]
    rep = {"cal_n": len(cal), "cal_agree": agree(ck, cal), "cal_enron_yes": sum(r["y"] for r in cal), "cal_claude_yes": sum(r["y"] for r in cal2),
           "cal_yes_to_no": sum(cal[i]["y"] == 1 and cal2[i]["y"] == 0 for i in range(len(cal))),
           "cal_no_to_yes": sum(cal[i]["y"] == 0 and cal2[i]["y"] == 1 for i in range(len(cal))),
           "dub_no_now_yes": sum(y[k] for k in keys["dub_no"]), "dub_yes_now_no": sum(1 - y[k] for k in keys["dub_yes"]),
           "train_yes_v1": sum(r["y"] for r in tr), "train_yes_v2": sum(r["y"] for r in tr2)}
    json.dump(tr2, open(D / "train_v2.json", "w"), ensure_ascii=False); json.dump(cal2, open(D / "cal_v2.json", "w"), ensure_ascii=False)
    json.dump(rep, open(D / "relabel_report.json", "w"), indent=2)
    v1 = json.load(open(_R / "kaggle" / "pkg_reply" / "mt_data.json"))
    out = {s: [{"task": "reply", "state": r["text"], "y": r["y"]} for r in rows] + [x for x in v1[s] if x["task"] != "reply"] for s, rows in (("train", tr2), ("cal", cal2))}
    rng = random.Random(0)
    for s in out: rng.shuffle(out[s])
    pkg = _R / "kaggle" / "pkg_reply_v2"; pkg.mkdir(parents=True, exist_ok=True); json.dump(out, open(pkg / "mt_data.json", "w"), ensure_ascii=False)
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    modes = {"pick": pick, "apply": apply}
    if len(sys.argv) < 2 or sys.argv[1] not in modes: sys.exit("usage: relabel_reply.py pick|apply")
    modes[sys.argv[1]]()
