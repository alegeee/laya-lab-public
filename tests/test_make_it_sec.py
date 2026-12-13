import csv, io, json, pathlib, shutil, subprocess, sys
import pytest
R = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = R / "scripts" / "data" / "make_it_sec.py"
SRC_CSV = R / "datasets" / "sec" / "it_review.csv"; SRC_TE = R / "datasets" / "sec" / "test.json"
pytestmark = pytest.mark.skipif(not (SRC_CSV.exists() and SRC_TE.exists()), reason="needs datasets/sec (scripts/data/build_sec.py, then make_it_sec.py draft)")


@pytest.fixture(scope="module")
def base_rows():
    """Valid reviewed rows built from the real draft (read-only copy); empty text_it filled with Italian text."""
    with open(SRC_CSV, newline="", encoding="utf-8-sig") as f: rows = list(csv.DictReader(f))
    for r in rows: r["text_it"] = "Ciao, è già pronto: più tardi ti scrivo. " + r["id"]
    return rows


def write(path, rows, enc="utf-8", delim=",", bom=False):
    buf = io.StringIO(newline=""); w = csv.writer(buf, delimiter=delim); w.writerow(["id", "source", "y", "text_en", "text_it"])
    for r in rows: w.writerow([r["id"], r["source"], r["y"], r["text_en"], r["text_it"]])
    data = buf.getvalue().encode(enc)
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data)


def run(tmp, rows=None, **kw):
    csvp, out = tmp / "r.csv", tmp / "out.json"
    if rows is not None: write(csvp, rows, **kw)
    env = {"IT_SEC_CSV": str(csvp), "IT_SEC_OUT": str(out), "IT_SEC_TESTJSON": str(tmp / "test.json"), "PATH": "/usr/bin:/bin"}
    shutil.copy(SRC_TE, tmp / "test.json")
    p = subprocess.run([sys.executable, str(SCRIPT), "import"], env=env, capture_output=True, text=True, cwd=R)
    return p, out


def test_comma_utf8_imports(tmp_path, base_rows):
    p, out = run(tmp_path, base_rows); assert p.returncode == 0, p.stderr
    d = json.loads(out.read_text(encoding="utf-8")); assert len(d) == 150
    assert all(set(r) == {"id", "source", "y", "text_it"} for r in d)
    assert d[0]["id"] == int(base_rows[0]["id"]) and "è già" in d[0]["text_it"]
    assert {r["source"] for r in d} == {"sms", "email"}


def test_bom_semicolon_identical(tmp_path, base_rows):
    a = tmp_path / "a"; b = tmp_path / "b"; a.mkdir(); b.mkdir()
    pa, oa = run(a, base_rows); pb, ob = run(b, base_rows, delim=";", bom=True)
    assert pa.returncode == 0 and pb.returncode == 0, pb.stderr
    assert oa.read_text(encoding="utf-8") == ob.read_text(encoding="utf-8")


def test_float_ids_accepted(tmp_path, base_rows):
    rows = [dict(r, id=r["id"] + ".0", y=r["y"] + ".0") for r in base_rows]
    p, out = run(tmp_path, rows, delim=";", bom=True); assert p.returncode == 0, p.stderr
    assert len(json.loads(out.read_text(encoding="utf-8"))) == 150


def test_flipped_y_fails_and_writes_nothing(tmp_path, base_rows):
    rows = [dict(r) for r in base_rows]; rows[3]["y"] = "1" if rows[3]["y"] == "0" else "0"
    p, out = run(tmp_path, rows); assert p.returncode != 0 and not out.exists()
    assert rows[3]["id"] in p.stderr


def test_blank_text_it_fails(tmp_path, base_rows):
    rows = [dict(r) for r in base_rows]; rows[5]["text_it"] = "  "
    p, out = run(tmp_path, rows); assert p.returncode != 0 and not out.exists() and rows[5]["id"] in p.stderr


def test_cp1252_imports_when_unambiguous(tmp_path, base_rows):
    # mac_roman would garble the non-ASCII text_en (so it fails the text_en check): only cp1252 passes and it is accepted
    try: write(tmp_path / "r.csv", base_rows, enc="cp1252")
    except UnicodeEncodeError: pytest.skip("EN text not encodable in cp1252")
    p, out = run(tmp_path); assert p.returncode == 0, p.stderr
    d = json.loads(out.read_text(encoding="utf-8")); assert len(d) == 150 and "è già pronto: più tardi" in d[0]["text_it"]


def test_invalid_utf8_unrecoverable_asks_reexport(tmp_path, base_rows):
    (tmp_path / "r.csv").write_bytes(b"id,source,y,text_en,text_it\n1,sms,0,x,\xff\xfe broken\n")
    p, out = run(tmp_path); assert p.returncode != 0 and not out.exists() and "CSV UTF-8" in p.stderr


def test_mojibake_fails(tmp_path, base_rows):
    rows = [dict(r) for r in base_rows]; rows[7]["text_it"] = "CittÃ  e perchÃ©"
    p, out = run(tmp_path, rows); assert p.returncode != 0 and not out.exists() and rows[7]["id"] in p.stderr


def test_mac_roman_mojibake_fails(tmp_path, base_rows):
    rows = [dict(r) for r in base_rows]; rows[3]["text_it"] = "Qui non c'√® campo"
    p, out = run(tmp_path, rows); assert p.returncode != 0 and not out.exists() and rows[3]["id"] in p.stderr


def test_usage_message(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, cwd=R)
    assert p.returncode != 0 and "usage" in p.stderr
