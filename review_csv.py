"""Robust reading of a CSV the user reviewed in Numbers/Excel: UTF-8 (with or without BOM), ',' or ';',
Mac Roman / cp1252 saves accepted only when exactly one reading passes the caller's checks. Plus masking of contacts."""
import csv, io, json, pathlib, re, sys
MOJIBAKE = ("�", "Ã", "â€", "√", "‚Ä")  # cp1252 and Mac Roman (Excel on Mac)
REEXPORT = 'The file is not UTF-8 (or its encoding is ambiguous): export it again from Numbers/Excel as "CSV UTF-8".'

def parse(text, cols):
    try: first = csv.Sniffer().sniff(text[:4096], delimiters=",;").delimiter
    except csv.Error: first = ","
    for d in (first, ";" if first == "," else ","):
        rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=d))
        rows = [{(k or "").strip(): (v or "") for k, v in r.items()} for r in rows]
        if rows and all(c in rows[0] for c in cols): return rows
    raise ValueError("invalid header: required columns " + ", ".join(cols)
                     + " (if Excel saved the file as a single column, export it again as comma-separated CSV UTF-8)")

def load(path, cols, check):
    raw = pathlib.Path(path).read_bytes(); results = []
    try: encs = [("utf-8-sig", raw.decode("utf-8-sig"))]
    except UnicodeDecodeError:
        encs = []
        for e in ("mac_roman", "cp1252"):
            try: encs.append((e, raw.decode(e)))
            except UnicodeDecodeError: pass
        if not encs: sys.exit(REEXPORT)
    for e, t in encs:
        try: rows = parse(t, cols)
        except ValueError as ex: results.append((e, [str(ex)], [])); continue
        results.append((e, *check(rows)))
    if len(encs) == 1 and encs[0][0] == "utf-8-sig":
        if results[0][1]: sys.exit("Import cancelled, no file written:\n- " + "\n- ".join(results[0][1]))
        return results[0][2]
    ok = [recs for _, errs, recs in results if not errs]
    if not ok or len({json.dumps(r, ensure_ascii=False) for r in ok}) > 1: sys.exit(REEXPORT)
    return ok[0]

_TLD = r"(?:com|net|org|edu|gov|mil|int|biz|info|uk|bm|ca|de|fr|ch|jp|au|br|mx|nl|ar|cl|ve|sg|hk|kr|nz|za|se|dk|fi|ie|pl|ru|cn|tw)"
# also 'a . b @ c . d . com' after prepare(); domain starts with a letter; spaced parts only when the chain ends in a known TLD
_EMAIL = re.compile(r"[\w+-]+(?:\s?\.\s?[\w+-]+)?\s?@\s?[a-z][\w-]*(?:\.[\w-]+)*(?:(?:\s?\.\s?[a-z][\w-]*)*?\s?\.\s?" + _TLD + r"\b)?", re.I)
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d \-().]{6,}\d(?![\w.])")  # no '/': dates stay
def _phone(m):
    g = m.group(); digits = sum(c.isdigit() for c in g)
    return "[phone]" if digits >= (9 if "." in g else 7) else g  # with dots: decimals stay, dotted phone numbers go
def mask(text): return _PHONE.sub(_phone, _EMAIL.sub("[email]", text))
