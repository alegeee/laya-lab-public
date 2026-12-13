"""laya-reply real test from the user's own messages. Everything stays in LAYA_PRIVATE_DIR/reply/ (default ~/laya-private/reply/) (outside the repo);
this script prints only counts, never texts.
'sample': Google Takeout mbox files (*.mbox) + optional WhatsApp exports (whatsapp/*.txt) -> real_review.csv to label + sample_meta.json.
'import': the labelled CSV -> real_test.json.
'calsample' / 'calimport': a second sample, disjoint from the test (cal_review.csv, cal_meta.json -> real_cal.json), to fit the threshold on your own mail.
'calsample' does not need LAYA_ME_EMAILS when the export marks sent mail with a Gmail label.  Env: LAYA_ME_EMAILS (your addresses, comma separated), LAYA_ME_NAME (your WhatsApp name)."""
import sys, pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_R)]
import csv, datetime as dt, unicodedata, email.header, email.utils, html, json, mailbox, os, random, re
import reply_data as rd, review_csv as rc
KEYS = rd.KEYS_DIR
ME = {a.strip().lower() for a in os.environ.get("LAYA_ME_EMAILS", "").split(",") if a.strip()}
ME_NAME = os.environ.get("LAYA_ME_NAME", "").strip()
N_TOTAL, N_REPLIED, N_CHAT, MIN_ROWS = 200, 60, 40, 100
COLS = ["id", "channel", "text", "label"]
SKIP_LABELS, SENT_LABELS = {"spam", "cestino", "trash", "bozze", "drafts"}, {"inviati", "posta inviata", "sent"}
YES, NO = {"yes", "y", "sì", "si"}, {"no", "n"}
def since(): return dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=365)

def _dec(v):
    try: return str(email.header.make_header(email.header.decode_header(v or "")))
    except Exception: return str(v or "")
def _body(m):
    parts = [p for p in m.walk() if p.get_content_type() == "text/plain" and not p.get_filename()] or [p for p in m.walk() if p.get_content_type() == "text/html"]
    if not parts: return ""
    p = parts[0]; raw = p.get_payload(decode=True) or b""
    try: t = raw.decode(p.get_content_charset() or "utf-8", "replace")
    except LookupError: t = raw.decode("utf-8", "replace")
    if p.get_content_type() == "text/html": t = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", " ", t)))
    return t

def _sent_threads(path):
    """Fast header-only pass: thread ids of your sent messages (any year), so older emails you replied to can be kept."""
    out, h, inh = set(), {}, False
    def done():
        if h.get("thr") and (h.get("frm") in ME or {l.strip().strip('"').lower() for l in h.get("lab", "").split(",")} & SENT_LABELS): out.add(h["thr"])
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"From "): done(); h, inh = {}, True; continue
            if not inh: continue
            if line in (b"\r\n", b"\n"): inh = False; continue
            l = line.decode("utf-8", "replace")
            if l.startswith("X-GM-THRID:"): h["thr"] = l[11:].strip()
            elif l.startswith("X-Gmail-Labels:"): h["lab"] = _dec(l[15:].strip())
            elif l.startswith("From:"): h["frm"] = (email.utils.parseaddr(_dec(l[5:].strip()))[1] or "").lower()
    done(); return out

def read_mbox(path):
    rec, sent, old_ok = [], {}, _sent_threads(path)  # older than a year: kept only in threads where you wrote
    for m in mailbox.mbox(str(path)):
        labels = {l.strip().strip('"').lower() for l in _dec(m.get("X-Gmail-Labels")).split(",")}
        if labels & SKIP_LABELS: continue
        try: t = email.utils.parsedate_to_datetime(m.get("Date", ""))
        except (TypeError, ValueError, IndexError): continue
        if t is None: continue
        if t.tzinfo is None: t = t.replace(tzinfo=dt.timezone.utc)
        subj = _dec(m.get("Subject")); thr = m.get("X-GM-THRID") or rd.norm_subject(subj)
        frm = (email.utils.parseaddr(_dec(m.get("From")))[1] or "").lower()
        if frm in ME or labels & SENT_LABELS: sent.setdefault(thr, []).append(t); continue
        if t < since() and thr not in old_ok: continue
        body = rd.strip_quoted(_body(m))
        if body: rec.append({"channel": "email", "text": rd.email_text(subj, body)[:3000], "thr": thr, "t": t, "recent": t >= since()})
    for r in rec: r["replied"] = any(d > r["t"] for d in sent.get(r.pop("thr"), ())); r.pop("t")
    return rec

_WA = re.compile(r"^\[?(\d{1,2})/(\d{1,2})/(\d{2,4}),? (\d{1,2}):(\d{2})(?::\d{2})?\]?(?: -)? ([^:]+): (.*)$")
def read_whatsapp(path):
    msgs = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.replace("‎", "").replace(" ", " "); m = _WA.match(line)
        if m:
            d, mo, y, h, mi, who, txt = m.groups(); y = int(y) + (2000 if len(y) == 2 else 0)
            try: t = dt.datetime(y, int(mo), int(d), int(h), int(mi), tzinfo=dt.timezone.utc)
            except ValueError: continue
            msgs.append([t, who.strip(), txt])
        elif msgs: msgs[-1][2] += "\n" + line
    merged = []  # consecutive messages of one sender within 5 minutes = one message
    for t, who, txt in msgs:
        if merged and merged[-1][1] == who and t - merged[-1][3] <= dt.timedelta(minutes=5): merged[-1][2] += "\n" + txt; merged[-1][3] = t
        else: merged.append([t, who, txt, t])
    out = []
    for i, (t, who, txt, last) in enumerate(merged):
        if who == ME_NAME or t < since() or (("omess" in txt.lower() or "omitted" in txt.lower()) and len(txt) < 40): continue
        nxt = merged[i + 1] if i + 1 < len(merged) else None
        out.append({"channel": "chat", "text": txt[:3000], "replied": bool(nxt and nxt[1] == ME_NAME and nxt[0] - last <= dt.timedelta(hours=24))})
    return out

CAL = {"csv": "cal_review.csv", "meta": "cal_meta.json", "out": "real_cal.json", "seed": 12}
TEST = {"csv": "real_review.csv", "meta": "sample_meta.json", "out": "real_test.json", "seed": 11}

def sample(files=TEST, need_me=True):
    if need_me and not ME: sys.exit("set LAYA_ME_EMAILS (your email addresses, comma separated)")
    mboxes, wa = sorted(KEYS.glob("*.mbox")), sorted((KEYS / "whatsapp").glob("*.txt"))
    if not mboxes: sys.exit(f"no .mbox file in {KEYS}")
    if wa and not ME_NAME: sys.exit("WhatsApp chats found: set LAYA_ME_NAME (your name as it appears in the chats)")
    em = [r for p in mboxes for r in read_mbox(p)]; ch = [r for p in wa for r in read_whatsapp(p)]
    if files is not TEST:  # never reuse a test message
        with open(KEYS / TEST["meta"], encoding="utf-8") as f: seen = {m["text"] for m in json.load(f)}
        em = [r for r in em if r["text"] not in seen]; ch = [r for r in ch if r["text"] not in seen]
    rng = random.Random(files["seed"])
    def take(pool, n): pool = pool[:]; rng.shuffle(pool); return pool[:max(0, n)]
    chat = take(ch, N_CHAT); rep = take([r for r in em if r["replied"]], N_REPLIED)  # replied: any year
    rest = take([r for r in em if not r["replied"] and r["recent"]], N_TOTAL - len(chat) - len(rep))  # the rest: last year only
    pick = rep + rest + chat; rng.shuffle(pick)
    with open(KEYS / files["csv"], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(COLS)
        for i, r in enumerate(pick): w.writerow([i, r["channel"], r["text"], ""])
    with open(KEYS / files["meta"], "w", encoding="utf-8") as f:
        json.dump([{"id": i, "channel": r["channel"], "replied": r["replied"], "text": r["text"]} for i, r in enumerate(pick)], f, ensure_ascii=False)
    print(f"emails read {len(em)} (you replied to {sum(r['replied'] for r in em)}), chat messages {len(ch)}")
    print(f"in the CSV {len(pick)}: emails you replied to {len(rep)}, other emails {len(rest)}, chat {len(chat)}")
    if len(rep) < N_REPLIED: print(f"warning: only {len(rep)} emails you replied to (target {N_REPLIED})")

def check(rows, meta):
    errs, recs, seen = [], [], set(); norm = lambda s: s.replace("\r\n", "\n").replace("\r", "\n").strip()
    bad = lambda msg, ids: errs.append(f"{msg}: {sorted(ids, key=str)[:20]}") if ids else None
    badnum, dup, unk, edited, nolab = [], [], [], [], []
    for r in rows:
        try: i = int(float(r["id"]))
        except (ValueError, OverflowError): badnum.append(None); continue  # no raw cell: it may hold message text
        if i in seen: dup.append(i)
        seen.add(i)
        if i not in meta: unk.append(i); continue
        if norm(r["text"]) != norm(meta[i]["text"]): edited.append(i)
        e = unicodedata.normalize("NFC", r["label"]).strip().lower()
        if e not in YES | NO: nolab.append(i); continue
        recs.append({"id": i, "channel": meta[i]["channel"], "text": meta[i]["text"], "y": int(e in YES)})
    if badnum: errs.append(f"non-numeric ids: {len(badnum)} rows")
    bad("duplicate ids", dup); bad("unknown ids", unk)
    bad("text changed or wrong encoding (do not edit the text column)", edited); bad("missing or invalid label (write yes or no)", nolab)
    if len(rows) < MIN_ROWS: errs.append(f"rows found {len(rows)}: at least {MIN_ROWS} required")
    return errs, recs

def do_import(files=TEST):
    for n in (files["meta"], files["csv"]):
        if not (KEYS / n).exists(): sys.exit(f"missing {KEYS / n}: run 'sample' first")
    with open(KEYS / files["meta"], encoding="utf-8") as f: meta = {m["id"]: m for m in json.load(f)}
    recs = rc.load(KEYS / files["csv"], COLS, lambda rows: check(rows, meta))
    with open(KEYS / files["out"], "w", encoding="utf-8") as f: f.write(json.dumps(recs, ensure_ascii=False))
    c = {(r["channel"], r["y"]) for r in recs}
    print(f"written {files['out']}:", len(recs), "messages;", ", ".join(f"{k[0]} {'yes' if k[1] else 'no'} {sum((r['channel'], r['y']) == k for r in recs)}" for k in sorted(c)))

if __name__ == "__main__":
    modes = {"sample": sample, "import": do_import, "calsample": lambda: sample(CAL, need_me=False), "calimport": lambda: do_import(CAL)}
    if len(sys.argv) < 2 or sys.argv[1] not in modes: sys.exit("usage: make_reply_real.py sample|import|calsample|calimport")
    KEYS.mkdir(parents=True, exist_ok=True); modes[sys.argv[1]]()
