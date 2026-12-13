"""Round 2 data: Twitter + PhraseBank EN (+ PhraseBank DE for multilingual), with within- and cross-language leak filtering."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)] + [str(_R / 'scripts' / d) for d in ('data', 'train', 'eval')]  # repo root + script dirs
import json, random, re
from datasets import load_dataset
m_ = {0: 0, 1: 2, 2: 1}   # PhraseBank 0 neg / 1 neu / 2 pos -> ours 0 bearish / 1 bullish / 2 neutral
V1 = json.load(open("datasets/fin_sent.json"))
fpb = [(x["sentence"], m_[x["label"]]) for x in load_dataset("warwickai/financial_phrasebank_mirror")["train"]]
de = load_dataset("scherrmann/financial_phrasebank_75agree_german")
DEtr = [(x["sentence"], m_[x["label"]]) for x in de["train"]]; DEcal = [(x["sentence"], m_[x["label"]]) for x in de["validation"]]
DEte = [(x["sentence"], m_[x["label"]]) for x in de["test"]]
norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
seen, uniq = set(), []
for t, y in fpb:                       # drop exact duplicates inside PhraseBank
    if norm(t) not in seen: seen.add(norm(t)); uniq.append((t, y))
random.Random(1).shuffle(uniq); n = len(uniq)
FPtr, FPcal, FPte = uniq[:int(.6*n)], uniq[int(.6*n):int(.8*n)], uniq[int(.8*n):]
def anchors(t):   # language-independent fingerprint: numbers + capitalised names (not sentence-initial)
    nums = set(re.findall(r"\d+(?:[.,]\d+)?", t)); nums = {x.replace(",", ".") for x in nums}
    caps = set(w for w in re.findall(r"(?<=\s)[A-Z][A-Za-z]{2,}", t))
    return nums | caps
def leaks(test, trains):
    idx = [anchors(t) for tr in trains for t, _ in tr]
    bad = set()
    for i, (t, _) in enumerate(test):
        a = anchors(t)
        if len(a) < 2: continue
        if any(len(a & b) / len(a | b) >= 0.6 for b in idx if b): bad.add(i)
    return bad
b1 = leaks(FPte, [DEtr, DEcal]); b2 = leaks(DEte, [FPtr, FPcal])
FPte_clean = [x for i, x in enumerate(FPte) if i not in b1]; DEte_clean = [x for i, x in enumerate(DEte) if i not in b2]
out = {"en_train": V1["train"] + FPtr, "en_cal": V1["cal"] + FPcal,
       "ml_train": V1["train"] + FPtr + DEtr, "ml_cal": V1["cal"] + FPcal + DEcal,
       "test_twitter": V1["test"], "test_fpb_en": FPte_clean, "test_fpb_de": DEte_clean}
json.dump(out, open("datasets/fin_v2.json", "w"))
print({k: len(v) for k, v in out.items()}, f"| PhraseBank EN: {len(fpb)-n} exact duplicates removed; EN test items dropped {len(b1)} for a DE match; DE test items dropped {len(b2)} for an EN match")
