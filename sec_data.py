"""laya-sec v1 data helpers: sources with hashes, verified download, readers, text preparation, duplicates, split.
Pure functions (no model). Third-party data lives in datasets/sec/ (git-ignored)."""
import collections, csv, hashlib, math, pathlib, random, re, urllib.request, zipfile
ROOT = pathlib.Path(__file__).resolve().parent
SEC_DIR = ROOT / "datasets" / "sec"
LABELS = ["legitimate", "suspicious"]
SOURCES = {
    "sms": {"url": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip", "file": "sms_spam_collection.zip",
            "sha256": "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3", "license": "CC BY 4.0", "credit": "Almeida & Hidalgo (2011), UCI ML Repository, doi:10.24432/C5CC84"},
    "email": {"url": "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/34085a032c123ca237f314a01a67909cdea35e34/Phishing_Email.csv",
              "file": "Phishing_Email.csv", "sha256": "18ef4fff1acb8986f0ab01e83ede6025420c829656af5a377560fce17e153b97", "license": "LGPL-3.0 (as declared; copy of a Kaggle dataset)",
              "credit": "zefang-liu/phishing-email-dataset (Hugging Face), from 'Phishing Email Detection' on Kaggle"},
}
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()
def fetch(name, dest=SEC_DIR):
    s = SOURCES[name]; dest = pathlib.Path(dest); dest.mkdir(parents=True, exist_ok=True); p = dest / s["file"]
    if not p.exists():
        req = urllib.request.Request(s["url"], headers={"User-Agent": "laya-lab/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(p, "wb") as f: f.write(r.read())
    got = sha256_file(p)
    if s["sha256"] and got != s["sha256"]:
        raise ValueError(f"{name}: hash {got} differs from the expected {s['sha256']} (file changed at the source?)")
    return p
def load_sms(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith("SMSSpamCollection"))
        lines = z.read(name).decode("utf-8", "replace").splitlines()
    out = []
    for ln in lines:
        lab, _, txt = ln.partition("\t")
        if lab in ("ham", "spam") and txt.strip(): out.append({"source": "sms", "text": txt.strip(), "y": int(lab == "spam")})
    return out
def load_email(csv_path):
    csv.field_size_limit(1 << 30); out = []
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            txt, typ = (r.get("Email Text") or "").strip(), r.get("Email Type")
            if txt and txt.lower() != "empty" and typ in ("Safe Email", "Phishing Email"):
                out.append({"source": "email", "text": txt, "y": int(typ == "Phishing Email")})
    return out

def prepare(text, max_chars=1000):
    """Same surface style for every source and language: lowercase, punctuation spaced out, single spaces, cut on a word."""
    t = re.sub(r"([^\w\s])", r" \1 ", text.replace("\r", " ").lower())
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars: t = t[:max_chars].rsplit(" ", 1)[0]
    return t

def tokens(text): return frozenset(re.findall(r"\w+", prepare(text)))
def dup_groups(texts, thr=0.8):
    """Union-find over exact and near duplicates (Jaccard of word sets >= thr, on the text the model sees).
    Exact prefix filtering: every pair with Jaccard >= thr shares a prefix token, so none is missed. Empty token sets group by exact prepared text."""
    S = [tokens(t) for t in texts]; parent = list(range(len(S))); df = collections.Counter(w for s in S for w in s)
    inv = collections.defaultdict(list); empty = {}
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, s in enumerate(S):
        if not s:
            j = empty.setdefault(prepare(texts[i]), i); parent[find(i)] = find(j); continue
        order = sorted(s, key=lambda w: (df[w], w)); pre = order[:len(s) - math.ceil(thr * len(s)) + 1]
        for j in {j for w in pre for j in inv[w]}:
            if len(s & S[j]) / len(s | S[j]) >= thr: parent[find(i)] = find(j)
        for w in pre: inv[w].append(i)
    return [find(i) for i in range(len(S))]
def dedup(records):
    """Keep the first record of each duplicate group; drop whole groups whose labels disagree. Returns (kept, n_removed)."""
    g = dup_groups([r["text"] for r in records]); members = collections.defaultdict(list)
    for i, gi in enumerate(g): members[gi].append(i)
    keep = sorted(m[0] for m in members.values() if len({records[i]["y"] for i in m}) == 1)
    return [records[i] for i in keep], len(records) - len(keep)
def split(records, seed=0, frac=(0.8, 0.1, 0.1)):
    """Deterministic train/cal/test split stratified by (source, y)."""
    by = collections.defaultdict(list)
    for r in records: by[(r["source"], r["y"])].append(r)
    rng = random.Random(seed); out = {"train": [], "cal": [], "test": []}
    for key in sorted(by):
        rs = by[key][:]; rng.shuffle(rs); n = len(rs); a, b = round(n * frac[0]), round(n * (frac[0] + frac[1]))
        out["train"] += rs[:a]; out["cal"] += rs[a:b]; out["test"] += rs[b:]
    for k in out: rng.shuffle(out[k])
    return out
