import csv, hashlib, zipfile
import pytest
import sec_data as sd

def test_sha256_file(tmp_path):
    p = tmp_path / "a.txt"; p.write_bytes(b"laya")
    assert sd.sha256_file(p) == hashlib.sha256(b"laya").hexdigest()

def test_fetch_rejects_wrong_hash(tmp_path, monkeypatch):
    (tmp_path / "x.bin").write_bytes(b"contenuto")
    monkeypatch.setitem(sd.SOURCES, "fake", {"url": "http://invalid", "file": "x.bin", "sha256": "0" * 64, "license": "-", "credit": "-"})
    with pytest.raises(ValueError):
        sd.fetch("fake", dest=tmp_path)

def test_fetch_accepts_right_hash(tmp_path, monkeypatch):
    (tmp_path / "x.bin").write_bytes(b"contenuto")
    monkeypatch.setitem(sd.SOURCES, "fake", {"url": "http://invalid", "file": "x.bin", "sha256": hashlib.sha256(b"contenuto").hexdigest(), "license": "-", "credit": "-"})
    assert sd.fetch("fake", dest=tmp_path) == tmp_path / "x.bin"

def test_load_sms(tmp_path):
    z = tmp_path / "sms.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("SMSSpamCollection", "ham\tOk see you at 5\nspam\tWIN a free prize now\nbad line\n")
    assert sd.load_sms(z) == [{"source": "sms", "text": "Ok see you at 5", "y": 0}, {"source": "sms", "text": "WIN a free prize now", "y": 1}]

def test_load_email(tmp_path):
    p = tmp_path / "e.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["", "Email Text", "Email Type"])
        w.writerow([0, "re : meeting notes", "Safe Email"]); w.writerow([1, "verify your account now", "Phishing Email"])
        w.writerow([2, "empty", "Safe Email"]); w.writerow([3, "", "Phishing Email"])
    assert sd.load_email(p) == [{"source": "email", "text": "re : meeting notes", "y": 0}, {"source": "email", "text": "verify your account now", "y": 1}]

from tasks import QUESTIONS, MESSAGE_LABELS

def test_message_question():
    assert MESSAGE_LABELS == sd.LABELS == ["legitimate", "suspicious"]
    assert list(QUESTIONS["message"]["crit"]) == MESSAGE_LABELS and QUESTIONS["message"]["t"] == "choice"

def test_prepare_removes_style_gap():
    assert sd.prepare("Re: Meeting, at 10!") == sd.prepare("re : meeting , at 10 !") == "re : meeting , at 10 !"

def test_prepare_keeps_accents_and_truncates_on_word():
    assert sd.prepare("L'Agenzia è qui") == "l ' agenzia è qui"
    out = sd.prepare("parola " * 300, max_chars=50)
    assert len(out) <= 50 and not out.endswith(" ") and out.split(" ")[-1] == "parola"

def test_dup_groups_exact_and_near():
    texts = ["WIN a FREE prize now!!! call 0800", "win a free prize now call 0800", "Meeting moved to 10 tomorrow", "completely different words here"]
    g = sd.dup_groups(texts)
    assert g[0] == g[1] and len({g[1], g[2], g[3]}) == 3

def test_dedup_keeps_first_and_drops_conflicts():
    recs = [{"source": "sms", "text": "free prize call now", "y": 1}, {"source": "sms", "text": "FREE prize, call now", "y": 1},
            {"source": "sms", "text": "see you at dinner", "y": 0}, {"source": "email", "text": "see you at dinner", "y": 1}]
    kept, removed = sd.dedup(recs)
    assert kept == [recs[0]] and removed == 3

def test_split_proportions_strata_and_determinism():
    recs = [{"source": s, "text": f"{s} {y} {i}", "y": y} for s in ("sms", "email") for y in (0, 1) for i in range(100)]
    a, b = sd.split(recs), sd.split(recs)
    assert a == b and {k: len(v) for k, v in a.items()} == {"train": 320, "cal": 40, "test": 40}
    for k in a:
        for s in ("sms", "email"):
            for y in (0, 1): assert sum(r["source"] == s and r["y"] == y for r in a[k]) == len(a[k]) // 4

def test_dup_groups_long_near_duplicate_pair_not_missed():
    shared = [f"w{i}" for i in range(50)]
    xs, ys = [f"x{i}" for i in range(5)], [f"y{i}" for i in range(5)]
    a, b = " ".join(shared + xs), " ".join(shared + ys)  # J = 50/60 ~ 0.83, differing words not rare
    fillers = [" ".join(xs), " ".join(ys), " ".join(shared[:25]), " ".join(shared[25:])]
    other = " ".join(f"zz{i}" for i in range(60))
    g = sd.dup_groups([a, b, other] + fillers)
    assert g[0] == g[1] and g[2] != g[0]

def test_dup_groups_sees_only_first_1000_prepared_chars():
    head = " ".join(f"word{i:03d}" for i in range(150))  # > 1000 chars
    ta, tb = " ".join(f"ta{i}" for i in range(300)), " ".join(f"tb{i}" for i in range(300))
    g = sd.dup_groups([head + " " + ta, head + " " + tb])
    assert g[0] == g[1]

def test_dup_groups_empty_token_sets_grouped_by_exact_text():
    g = sd.dup_groups(["!!!", "!!!", "ok"])
    assert g[0] == g[1] and g[2] != g[0]
