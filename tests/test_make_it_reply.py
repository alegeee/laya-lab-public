import csv, json, pathlib, shutil, subprocess, sys
R = pathlib.Path(__file__).resolve().parents[1]; SCRIPT = R / "scripts" / "data" / "make_it_reply.py"
COLS = ["id", "y_proxy", "text_en", "text_it", "label"]

def fake_test(tmp):
    te = [{"source": "enron", "text": f"subject : item {i} call 713-853-1234 ?", "y": i % 2, "group": f"g{i}"} for i in range(400)]
    (tmp / "test.json").write_text(json.dumps(te), encoding="utf-8")

def run(tmp, mode):
    env = {"IT_REPLY_CSV": str(tmp / "r.csv"), "IT_REPLY_OUT": str(tmp / "out.json"), "IT_REPLY_TESTJSON": str(tmp / "test.json"), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, str(SCRIPT), mode], env=env, capture_output=True, text=True, cwd=R)

def fill(tmp, change=None):
    with open(tmp / "r.csv", newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    for r in rows: r["text_it"] = "oggetto : voce " + r["id"] + " chiama 02 1234 5678 ?"
    if change: change(rows)
    with open(tmp / "r.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)

def test_draft_then_import(tmp_path):
    fake_test(tmp_path); p = run(tmp_path, "draft"); assert p.returncode == 0, p.stderr
    with open(tmp_path / "r.csv", newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    assert len(rows) == 150 and sum(r["y_proxy"] == "1" for r in rows) == 75
    assert all("[phone]" in r["text_en"] and r["label"] in ("yes", "no") for r in rows)
    fill(tmp_path, lambda rows: rows[0].update(label="no" if rows[0]["label"] == "yes" else "yes"))
    p = run(tmp_path, "import"); assert p.returncode == 0, p.stderr
    d = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert len(d) == 150 and set(d[0]) == {"id", "y", "y_proxy", "text_it"} and d[0]["y"] != d[0]["y_proxy"]
    assert all("[phone]" in r["text_it"] for r in d)

def test_import_rejects_missing_translation_and_bad_label(tmp_path):
    fake_test(tmp_path); run(tmp_path, "draft")
    fill(tmp_path, lambda rows: (rows[0].update(text_it=""), rows[1].update(label="maybe")))
    p = run(tmp_path, "import"); assert p.returncode != 0 and "missing translation" in p.stderr and "invalid label" in p.stderr
    assert not (tmp_path / "out.json").exists()
