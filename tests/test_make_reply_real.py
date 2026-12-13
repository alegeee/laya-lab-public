import csv, datetime as dt, email.message, email.utils, importlib.util, json, mailbox, pathlib
import pytest
R = pathlib.Path(__file__).resolve().parents[1]

@pytest.fixture
def mod(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_reply_real", R / "scripts" / "data" / "make_reply_real.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.setattr(m, "KEYS", tmp_path); monkeypatch.setattr(m, "ME", {"io@example.com"}); monkeypatch.setattr(m, "ME_NAME", "Io")
    monkeypatch.setattr(m, "N_TOTAL", 6); monkeypatch.setattr(m, "N_REPLIED", 1); monkeypatch.setattr(m, "N_CHAT", 2); monkeypatch.setattr(m, "MIN_ROWS", 1)
    return m

def mail(frm, subj, days_ago, body, labels="Posta in arrivo", thr="t1"):
    e = email.message.EmailMessage(); e["From"] = frm; e["To"] = "io@example.com"; e["Subject"] = subj
    e["Date"] = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago))
    e["X-Gmail-Labels"] = labels; e["X-GM-THRID"] = thr; e.set_content(body); return e

def make_inputs(tmp):
    mb = mailbox.mbox(str(tmp / "posta.mbox"))
    for e in [mail("anna@example.com", "Cena?", 10, "Vieni sabato?", thr="t1"), mail("io@example.com", "Re: Cena?", 9, "Sì!", labels="Inviati", thr="t1"),
              mail("news@shop.it", "Saldi", 5, "Sconti del 50%", thr="t2"), mail("x@spam.biz", "Vinci", 3, "clicca", labels="Spam", thr="t3"),
              mail("old@example.com", "Vecchia", 400, "anno scorso", thr="t4"), mail("bob@example.com", "Report", 2, "Ecco il report.\nIl giorno lun Bob ha scritto:\nvecchio", thr="t5")]:
        mb.add(e)
    mb.flush()
    (tmp / "whatsapp").mkdir()
    d = (dt.datetime.now() - dt.timedelta(days=3)).strftime("%d/%m/%y")
    (tmp / "whatsapp" / "chat.txt").write_text(f"[{d}, 10:00:00] Marta: ci vediamo domani?\n[{d}, 10:01:00] Marta: alle 9\n[{d}, 10:30:00] Io: sì\n"
                                               f"[{d}, 11:00:00] Marta: ok a domani\n{d}, 12:00 - Luca: ‎immagine omessa\n", encoding="utf-8")

def test_read_mbox(mod, tmp_path):
    make_inputs(tmp_path); em = mod.read_mbox(tmp_path / "posta.mbox")
    by = {r["text"].split("\n")[0]: r for r in em}
    assert set(by) == {"Subject: Cena?", "Subject: Saldi", "Subject: Report"}
    assert by["Subject: Cena?"]["replied"] and not by["Subject: Saldi"]["replied"]
    assert by["Subject: Report"]["text"] == "Subject: Report\nEcco il report."

def test_read_whatsapp(mod, tmp_path):
    make_inputs(tmp_path); ch = mod.read_whatsapp(tmp_path / "whatsapp" / "chat.txt")
    assert [(r["text"], r["replied"]) for r in ch] == [("ci vediamo domani?\nalle 9", True), ("ok a domani", False)]

def test_sample_and_import(mod, tmp_path, capsys):
    make_inputs(tmp_path); mod.sample()
    printed = capsys.readouterr().out; assert "Cena" not in printed and "Vieni" not in printed  # only counts
    with open(tmp_path / "real_review.csv", newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    assert len(rows) == 5 and {r["channel"] for r in rows} == {"email", "chat"} and all(r["label"] == "" for r in rows)
    assert "replied" not in rows[0]
    for r in rows: r["label"] = "sì" if "?" in r["text"] else "no"
    with open(tmp_path / "real_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "channel", "text", "label"]); w.writeheader(); w.writerows(rows)
    mod.do_import(); d = json.loads((tmp_path / "real_test.json").read_text(encoding="utf-8"))
    assert len(d) == 5 and sum(r["y"] for r in d) == 2 and set(d[0]) == {"id", "channel", "text", "y"}

def test_import_rejects_unlabelled_and_edited(mod, tmp_path):
    make_inputs(tmp_path); mod.sample()
    with open(tmp_path / "real_review.csv", newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    rows[0]["text"] = "cambiato"; rows[0]["label"] = "sì"
    with open(tmp_path / "real_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "channel", "text", "label"]); w.writeheader(); w.writerows(rows)
    with pytest.raises(SystemExit) as e: mod.do_import()
    assert "text changed" in str(e.value) and "missing or invalid label" in str(e.value) and not (tmp_path / "real_test.json").exists()

def test_check_hides_bad_cells_and_accepts_nfd(mod):
    import unicodedata
    meta = {0: {"channel": "email", "text": "a"}, 1: {"channel": "chat", "text": "b"}}
    rows = [{"id": "testo privato del messaggio", "text": "a", "label": "sì"},
            {"id": "1", "text": "b", "label": unicodedata.normalize("NFD", "sì")}]
    errs, recs = mod.check(rows, meta)
    assert errs == ["non-numeric ids: 1 rows"] and "privato" not in str(errs)
    assert recs == [{"id": 1, "channel": "chat", "text": "b", "y": 1}]

def test_italian_gmail_sent_label(mod, tmp_path):
    mb = mailbox.mbox(str(tmp_path / "p.mbox"))
    mb.add(mail("anna@example.com", "Ciao", 5, "Ci sei?", thr="z"))
    mb.add(mail("altro@example.com", "Re: Ciao", 4, "sì", labels="Posta inviata", thr="z")); mb.flush()
    assert [r["replied"] for r in mod.read_mbox(tmp_path / "p.mbox")] == [True]

def test_old_email_kept_only_if_you_replied(mod, tmp_path):
    mb = mailbox.mbox(str(tmp_path / "p.mbox"))
    mb.add(mail("prof@uni.it", "Esame", 500, "Mi confermi la data?", thr="a"))
    mb.add(mail("io@example.com", "Re: Esame", 499, "Confermo", labels="Posta inviata", thr="a"))
    mb.add(mail("news@shop.it", "Promo", 500, "Sconti", thr="b")); mb.flush()
    em = mod.read_mbox(tmp_path / "p.mbox")
    assert [(r["replied"], r["recent"]) for r in em] == [(True, False)]

def test_cal_sample_is_disjoint_from_test(mod, tmp_path):
    make_inputs(tmp_path); mod.sample()
    with open(tmp_path / "sample_meta.json", encoding="utf-8") as f: test_texts = {m["text"] for m in json.load(f)}
    mod.sample(mod.CAL, need_me=False)
    with open(tmp_path / "cal_meta.json", encoding="utf-8") as f: cal = json.load(f)
    assert not ({m["text"] for m in cal} & test_texts)
    assert (tmp_path / "real_review.csv").exists() and (tmp_path / "cal_review.csv").exists()
