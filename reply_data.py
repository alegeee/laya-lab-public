"""laya-reply v1 data helpers: Enron source, reading the maildir straight from the tar, headers, quoted-text stripping,
labels from real replies, balancing, split by conversation. Third-party data lives in datasets/reply/ (git-ignored)."""
import collections, datetime as dt, email, email.utils, os, pathlib, random, re, shutil, tarfile, urllib.request
import sec_data as sd
ROOT = pathlib.Path(__file__).resolve().parent
REPLY_DIR = ROOT / "datasets" / "reply"
KEYS_DIR = pathlib.Path(os.environ.get("LAYA_PRIVATE_DIR") or pathlib.Path.home() / "laya-private") / "reply"
LABELS = ["no_reply", "needs_reply"]
SOURCES = {"enron": {"url": "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz", "file": "enron_mail_20150507.tar.gz",
                     "sha256": "b3da1b3fe0369ec3140bb4fbce94702c33b7da810ec15d718b3fadf5cd748ca7",
                     "license": "no licence stated by CMU; made public by FERC (2003)",
                     "credit": "Enron Email Dataset, CALO Project / CMU (May 7, 2015 version)"}}
SENT_FOLDERS = {"sent", "sent_items", "_sent_mail", "sent_mail"}
SKIP_FOLDERS = {"all_documents", "discussion_threads"}  # Lotus views: copies of messages already in other folders

def fetch(dest=REPLY_DIR):
    s = SOURCES["enron"]; dest = pathlib.Path(dest); dest.mkdir(parents=True, exist_ok=True); p = dest / s["file"]
    if not p.exists():
        req = urllib.request.Request(s["url"], headers={"User-Agent": "laya-lab/1.0"})
        tmp = p.with_name(p.name + ".part")
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f: shutil.copyfileobj(r, f, 1 << 20)
        os.replace(tmp, p)
    got = sd.sha256_file(p)
    if s["sha256"] and got != s["sha256"]:
        raise ValueError(f"enron: hash {got} differs from the expected {s['sha256']} (file changed at the source?)")
    if not s["sha256"]: print("enron: sha256 to record in reply_data.SOURCES:", got)
    return p

def iter_tar(path):
    """(custodian, folder lowercased, raw bytes) for every message file under maildir/<custodian>/<folder>/..."""
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            parts = m.name.split("/")
            if not m.isfile() or len(parts) < 4 or parts[0] != "maildir": continue
            yield parts[1], parts[2].lower(), tf.extractfile(m).read()

def _addrs(v): return {a.lower() for _, a in email.utils.getaddresses([v or ""]) if "@" in a}
def parse_message(raw):
    m = email.message_from_bytes(raw)
    try: t = email.utils.parsedate_to_datetime(m.get("Date", ""))
    except (TypeError, ValueError, IndexError): return None
    if t is None or t.tzinfo is None: return None
    body = m.get_payload()
    if not isinstance(body, str): body = ""
    frm = _addrs(m.get("From"))
    return {"id": (m.get("Message-ID") or "").strip(), "from": min(frm) if frm else "", "to": _addrs(m.get("To")), "cc": _addrs(m.get("Cc")),
            "subject": str(m.get("Subject") or "").strip(), "date": t, "body": body[:6000]}

_PREFIX = re.compile(r"^\s*(?:(?:re|fw|fwd|r|i)\s*(?:\[\d+\])?\s*:\s*)+", re.I)
def norm_subject(s): return re.sub(r"\s+", " ", _PREFIX.sub("", s or "")).strip().lower()
def is_reply_subject(s): return bool(re.match(r"^\s*(?:re|r)\s*(?:\[\d+\])?\s*:", s or "", re.I))

_CUT = re.compile("|".join(f"(?:{c})" for c in [
    r"^\s*-+\s*original message\s*-+", r"^\s*-+\s*forwarded by", r"^\s*-+\s*messaggio originale\s*-+", r"^\s*-+\s*messaggio inoltrato\s*-+",
    r"^on [^\n]{0,200}(?:\n[^\n]{0,200})?wrote:\s*$", r"^il giorno [^\n]{0,200}(?:\n[^\n]{0,200})?ha scritto:\s*$", r"^from:\s.*\n(?:sent|date|to):"]), re.I | re.M)
def strip_quoted(body):
    """Keep only what the sender wrote: cut at the first quoted/forwarded block, drop '>' lines."""
    m = _CUT.search(body or ""); body = (body or "")[:m.start()] if m else (body or "")
    return "\n".join(l.rstrip() for l in body.splitlines() if not l.lstrip().startswith(">")).strip()

def email_text(subject, body): return f"Subject: {subject}\n{body}"

def own_address(sent):
    c = collections.Counter(m["from"] for m in sent if m["from"])
    return c.most_common(1)[0][0] if c else ""

def label_custodian(received, sent, me, window=dt.timedelta(days=7), min_sent=50):
    """Records for the messages this person received (in To or Cc, from someone else). y=1 if they wrote back to the sender
    with subject 'Re: <same normalized subject>' within the window. Only if the sent folder is active and covers the date."""
    sent = [m for m in sent if m["from"] == me]
    if len(sent) < min_sent: return []
    lo, hi = min(m["date"] for m in sent), max(m["date"] for m in sent) - window
    idx = collections.defaultdict(list)
    for m in sent:
        if is_reply_subject(m["subject"]):
            for a in m["to"] | m["cc"]: idx[(a, norm_subject(m["subject"]))].append(m["date"])
    out = []
    for m in received:
        if not m["from"] or m["from"] == me or me not in (m["to"] | m["cc"]) or not lo <= m["date"] <= hi: continue
        body = strip_quoted(m["body"])
        if not body: continue
        ns = norm_subject(m["subject"])
        y = int(any(m["date"] < d <= m["date"] + window for d in idx.get((m["from"], ns), ())))
        out.append({"source": "enron", "text": email_text(m["subject"], body), "y": y, "group": ns or m["id"]})
    return out

def balance(records, n=20000, pos_rate=0.35, seed=0):
    """At most n records with the given share of y=1 (fewer if there are not enough positives)."""
    rng = random.Random(seed); pos = [r for r in records if r["y"] == 1]; neg = [r for r in records if r["y"] == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    k = min(len(pos), round(n * pos_rate)); kn = min(len(neg), round(k * (1 - pos_rate) / pos_rate))
    out = pos[:k] + neg[:kn]; rng.shuffle(out); return out

def group_split(records, seed=0, frac=(0.8, 0.1, 0.1)):
    """Deterministic split where every conversation (record['group']) goes whole into one part."""
    g = collections.defaultdict(list)
    for r in records: g[r["group"]].append(r)
    keys = sorted(g); rng = random.Random(seed); rng.shuffle(keys)
    n = len(records); a, b = frac[0] * n, (frac[0] + frac[1]) * n; out = {"train": [], "cal": [], "test": []}; done = 0
    for k in keys:
        out["train" if done < a else "cal" if done < b else "test"] += g[k]; done += len(g[k])
    for k in out: rng.shuffle(out[k])
    return out
