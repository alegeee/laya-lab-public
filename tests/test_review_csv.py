import pytest
import review_csv as rc
COLS = ["id", "a"]
def ok(rows): return [], [dict(r) for r in rows]

def test_utf8_comma(tmp_path):
    p = tmp_path / "x.csv"; p.write_text("id,a\n1,è già\n", encoding="utf-8")
    assert rc.load(p, COLS, ok) == [{"id": "1", "a": "è già"}]

def test_bom_semicolon(tmp_path):
    p = tmp_path / "x.csv"; p.write_bytes(b"\xef\xbb\xbf" + "id;a\n1;è\n".encode())
    assert rc.load(p, COLS, ok) == [{"id": "1", "a": "è"}]

def test_mac_roman_decoded_when_unambiguous(tmp_path):
    p = tmp_path / "x.csv"; p.write_bytes("id,a\n1,è\n".encode("mac_roman"))
    no_moji = lambda rows: ([] if not any(m in r["a"] for r in rows for m in rc.MOJIBAKE) else ["moji"], [dict(r) for r in rows])
    assert rc.load(p, COLS, no_moji) == [{"id": "1", "a": "è"}]

def test_bad_header_exits(tmp_path):
    p = tmp_path / "x.csv"; p.write_text("x,y\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="invalid header"):
        rc.load(p, COLS, ok)

def test_check_errors_exit(tmp_path):
    p = tmp_path / "x.csv"; p.write_text("id,a\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Import cancelled"):
        rc.load(p, COLS, lambda rows: (["sbagliato"], []))

@pytest.mark.parametrize("s,out", [("write to pat.sample@enron.com today", "write to [email] today"),
                                   ("write to pat . sample @ enron . com today", "write to [email] today"),  # text after prepare()
                                   ("sam example @ ect wrote", "sam [email] wrote"),                          # Lotus address
                                   ("call 713-853-1234 or +39 347 569 8789", "call [phone] or [phone]"),
                                   ("call 713 - 853 - 1234 now", "call [phone] now"),
                                   ("on 05 / 14 / 2001 , Q3 2001 numbers : 12 . 5", "on 05 / 14 / 2001 , Q3 2001 numbers : 12 . 5"),
                                   ("tim @ ect . thanks a lot", "[email] . thanks a lot"),
                                   ("pat@enron.com . Thanks", "[email] . Thanks"),
                                   ("hi @ 5 pm", "hi @ 5 pm"),
                                   ("price @ 10 . 5 usd", "price @ 10 . 5 usd"),
                                   ("Q3 2001 12 . 5", "Q3 2001 12 . 5"),
                                   ("call 713 . 837 . 1638 today", "call [phone] today"),
                                   ("x @ mail . exampleconsulting . com ok", "[email] ok"),
                                   ("y @ ibl . bm .", "[email] ."),
                                   ("tim @ ect . so we go . com", "[email] . so we go . com")])
def test_mask(s, out):
    assert rc.mask(s) == out
