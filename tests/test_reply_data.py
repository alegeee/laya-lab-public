import datetime as dt, hashlib, io, tarfile
import pytest
import reply_data as rd

RAW = (b"Message-ID: <1.JavaMail.evans@thyme>\r\nDate: Mon, 14 May 2001 16:39:00 -0700 (PDT)\r\n"
       b"From: pat.sample@enron.com\r\nTo: sam.example@enron.com, lee.demo@enron.com\r\n"
       b"Cc: kim.test@enron.com\r\nSubject: RE: Forecast\r\n\r\n"
       b"Can you send me the numbers by Friday?\r\n\r\n -----Original Message-----\r\nFrom: Tim\r\nold text\r\n")

def test_parse_message_fields():
    m = rd.parse_message(RAW)
    assert m["from"] == "pat.sample@enron.com"
    assert m["to"] == {"sam.example@enron.com", "lee.demo@enron.com"} and m["cc"] == {"kim.test@enron.com"}
    assert m["subject"] == "RE: Forecast" and m["date"].tzinfo is not None
    assert m["date"].astimezone(dt.timezone.utc) == dt.datetime(2001, 5, 14, 23, 39, tzinfo=dt.timezone.utc)

def test_parse_message_bad_date_is_none():
    assert rd.parse_message(b"From: a@b.com\r\nDate: not a date\r\nSubject: x\r\n\r\nbody") is None

@pytest.mark.parametrize("s,out", [("RE: Forecast", "forecast"), ("Re: re:FW: Forecast  Q3", "forecast q3"),
                                   ("Fwd: hello", "hello"), ("R: I: Riunione", "riunione"), ("", "")])
def test_norm_subject(s, out):
    assert rd.norm_subject(s) == out

def test_is_reply_subject():
    assert rd.is_reply_subject("RE: x") and rd.is_reply_subject("re:x") and rd.is_reply_subject("R: x")
    assert not rd.is_reply_subject("FW: x") and not rd.is_reply_subject("Report")

@pytest.mark.parametrize("body,out", [
    ("Can you send it?\n\n -----Original Message-----\nFrom: Tim\nold", "Can you send it?"),
    ("Thanks\n---------------------- Forwarded by Pat Q Sample/HOU/ECT on 05/14/2001\nold", "Thanks"),
    ("ok\n> quoted line\nsee you", "ok\nsee you"),
    ("Sure.\nOn Mon, May 14, 2001 at 4:39 PM Tim wrote:\nold", "Sure."),
    ("Va bene.\nIl giorno lun 14 mag 2026 alle 10:00 Marco ha scritto:\nvecchio", "Va bene."),
    ("Sure.\nOn Mon, May 14, 2001 at 4:39 PM Sam Example <tim@x.com>\nwrote:\nold", "Sure."),
    ("Va bene.\nIl giorno lun 14 mag 2026 alle ore 10:00 Marco Rossi <m@x.it>\nha scritto:\nvecchio", "Va bene."),
    ("Ciao\nFrom: Sam Example\nSent: Monday\nold", "Ciao"),
    ("Sam Example@ECT\n05/14/2001 04:39 PM\nnothing to cut", "Sam Example@ECT\n05/14/2001 04:39 PM\nnothing to cut"),
])
def test_strip_quoted(body, out):
    assert rd.strip_quoted(body) == out

def test_email_text():
    assert rd.email_text("Forecast", "numbers?") == "Subject: Forecast\nnumbers?"

def test_iter_tar_reads_maildir(tmp_path):
    p = tmp_path / "t.tar.gz"
    with tarfile.open(p, "w:gz") as tf:
        for name, data in [("maildir/sample-p/sent/1.", RAW), ("maildir/sample-p/Inbox/2.", RAW), ("maildir/sample-p/x", b"skip"), ("README", b"skip")]:
            ti = tarfile.TarInfo(name); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    got = list(rd.iter_tar(p))
    assert [(c, f) for c, f, _ in got] == [("sample-p", "sent"), ("sample-p", "inbox")] and got[0][2] == RAW

def test_fetch_rejects_wrong_hash(tmp_path, monkeypatch):
    (tmp_path / "x.bin").write_bytes(b"contenuto")
    monkeypatch.setitem(rd.SOURCES, "enron", dict(rd.SOURCES["enron"], file="x.bin", sha256="0" * 64))
    with pytest.raises(ValueError):
        rd.fetch(dest=tmp_path)

def test_fetch_accepts_right_hash(tmp_path, monkeypatch):
    (tmp_path / "x.bin").write_bytes(b"contenuto")
    monkeypatch.setitem(rd.SOURCES, "enron", dict(rd.SOURCES["enron"], file="x.bin", sha256=hashlib.sha256(b"contenuto").hexdigest()))
    assert rd.fetch(dest=tmp_path) == tmp_path / "x.bin"

T0 = dt.datetime(2001, 5, 1, 9, 0, tzinfo=dt.timezone.utc)
ME = "me@enron.com"
def msg(frm, to, subject, days, body="please confirm the numbers", cc=()):
    return {"id": f"<{frm}{subject}{days}>", "from": frm, "to": set(to), "cc": set(cc), "subject": subject, "date": T0 + dt.timedelta(days=days), "body": body}
def sent_box(extra=()):
    return [msg(ME, ["x@enron.com"], f"note {i}", i * 0.5) for i in range(60)] + list(extra)

def test_own_address():
    assert rd.own_address(sent_box()) == ME and rd.own_address([]) == ""

def test_label_custodian_reply_within_window():
    rec = [msg("a@enron.com", [ME], "Forecast", 1), msg("b@enron.com", [ME], "Lunch", 2), msg("c@enron.com", [ME], "Late", 3)]
    sent = sent_box([msg(ME, ["a@enron.com"], "RE: Forecast", 2), msg(ME, ["c@enron.com"], "RE: Late", 11)])
    out = {r["group"]: r["y"] for r in rd.label_custodian(rec, sent, ME)}
    assert out == {"forecast": 1, "lunch": 0, "late": 0}  # reply to 'late' after 8 days: outside the window

def test_label_custodian_filters():
    rec = [msg(ME, [ME], "self", 1), msg("a@enron.com", ["other@enron.com"], "not to me", 1),
           msg("a@enron.com", [ME], "after the sent period", 40), msg("a@enron.com", [ME], "empty", 1, body="> only quoted"),
           msg("a@enron.com", ["z@enron.com"], "cc ok", 1, cc=[ME])]
    out = rd.label_custodian(rec, sent_box(), ME)
    assert [r["group"] for r in out] == ["cc ok"]

def test_label_custodian_needs_active_sent_folder():
    assert rd.label_custodian([msg("a@enron.com", [ME], "x", 1)], sent_box()[:10], ME) == []

def test_label_custodian_text_and_group():
    r = rd.label_custodian([msg("a@enron.com", [ME], "FW: Plan", 1, body="see below\n-----Original Message-----\nold")], sent_box(), ME)[0]
    assert r == {"source": "enron", "text": "Subject: FW: Plan\nsee below", "y": 0, "group": "plan"}

def test_balance_rate_and_size():
    recs = [{"y": 1, "i": i} for i in range(1000)] + [{"y": 0, "i": i} for i in range(9000)]
    b = rd.balance(recs, n=2000, pos_rate=0.35, seed=0)
    assert len(b) == 2000 and sum(r["y"] for r in b) == 700
    b2 = rd.balance(recs, n=20000, pos_rate=0.35, seed=0)  # not enough positives: all of them, negatives in proportion
    assert sum(r["y"] for r in b2) == 1000 and len(b2) == 1000 + round(1000 * 0.65 / 0.35)

def test_group_split_keeps_groups_together():
    recs = [{"y": i % 3 == 0, "group": f"g{i // 4}", "i": i} for i in range(4000)]
    parts = rd.group_split(recs, seed=0)
    groups = {k: {r["group"] for r in v} for k, v in parts.items()}
    assert not (groups["train"] & groups["test"]) and not (groups["train"] & groups["cal"]) and not (groups["cal"] & groups["test"])
    assert sum(len(v) for v in parts.values()) == 4000 and abs(len(parts["train"]) - 3200) <= 8 and abs(len(parts["test"]) - 400) <= 8
    assert rd.group_split(recs, seed=0) == parts

def test_reply_question():
    from tasks import QUESTIONS, REPLY_LABELS
    assert REPLY_LABELS == ["no_reply", "needs_reply"] and list(QUESTIONS["reply"]["crit"]) == REPLY_LABELS
