"""Rule-based key-field extraction from OCR rows (the non-ML baseline).

Fields follow the SROIE schema: company, date, address, total.
Rules were written against the dev split only; the test split is never looked at
while tuning.
"""
from __future__ import annotations

import re

FIELDS = ("company", "date", "address", "total")

COMPANY_HINTS = re.compile(
    r"SDN\.?\s*BHD|BERHAD|ENTERPRISE|TRADING|RESTAURANT|RESTORAN|STORE|MART|"
    r"S/B|BAKERY|HARDWARE|STATIONERY|PHARMACY|CAFE|KEDAI|PERNIAGAAN|\(M\)|\bBHD\b|PLT|CORPORATION|HOLDINGS",
    re.I)
# rows that end the address block
ADDR_STOP = re.compile(
    r"\bTEL\b|TEL[:.]|\bFAX\b|PHONE|\bH/?P\b|GST|TAX\s*INV|INVOICE|RECEIPT|\bDATE\b|"
    r"CASHIER|\bBILL\b|\bTABLE\b|EMAIL|E-MAIL|WWW\.|\.COM\b|ID\s*NO|REG\b|SST|\bR[O0]C\b|"
    r"\bT\s*:|\d{1,2}:\d{2}",
    re.I)
REG_NO = re.compile(r"\(?\s*(CO\.?\s*REG|COMPANY\s*NO|ROC)?[\s.:]*\d{4,}-?[A-Z]\s*\)?$|\d{6,}-[A-Z]", re.I)
PHONE = re.compile(r"\b0\d{1,2}[- ]?\d{3,4}[ -]?\d{3,4}\b")
DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4}|\d{2})(?!\d{3})"
    # v2: OCR often glues the time onto the year ("03Mar201818:22") -- accept a
    # 4-digit year when it is directly followed by an H:MM / HH:MM time
    r"|(?<!\d)(\d{1,2})\s?[-/ ]?\s?(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s?[-/ ,]?\s?"
    r"(\d{4}(?=\d{1,2}:\d)|(?:\d{4}|\d{2})(?!\d))"
    r"|(?<!\d)(20\d{2})[/\-.](\d{1,2})[/\-.](\d{1,2})(?!\d)",
    re.I)
AMOUNT = re.compile(r"(?<![\d.])(\d{1,5}(?:,\d{3})*[.,]\d{2})(?!\d)")
TOTAL_KEYS = [  # (pattern, priority) -- higher priority wins
    (re.compile(r"TOTAL\s*ROUND|ROUND(ED)?\s*TOTAL|TOTAL\s*\w*OUNDED", re.I), 6),
    # "TOTAL SALES (INCLUSIVE OF GST)" / "TOTAL INCL. GST" is the payable amount on
    # Malaysian GST receipts; "TOTAL INCLUDES GST 6% 0.74" is the tax line (priority 2)
    (re.compile(r"INCL(USIVE)?\.?\s*(OF\s*)?GST|WITH\s*GST|GRAND\s*TOTAL|NETT?\s*TOTAL|TOTAL\s*NETT?",
                re.I), 5),
    (re.compile(r"TOTAL\s*(AMOUNT|AMT|PAYABLE|DUE|\(RM\)|RM|SALES?)|AMOUNT\s*DUE", re.I), 4),
    (re.compile(r"TOTAL\s*INCLUDES", re.I), 2),
    (re.compile(r"(?<!SUB)(?<!SUB )(?<!SUB-)TOTAL", re.I), 3),
]
TOTAL_EXCLUDE = re.compile(
    r"SUB\s*-?\s*TOTAL|EXCL|TOTAL\s*(QTY|QUANTITY|ITEM|GST|TAX|SAVING|DISC)|TAX\s*TOTAL|"
    r"\bQTY\b|CHANGE|TENDER|ROUNDING\s*ADJ", re.I)


def _upper_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def _is_header_noise(row: str) -> bool:
    # handwritten/stamped names on SROIE receipts are OCR'd as lowercase text
    return _upper_ratio(row) < 0.6 or len(re.sub(r"[^A-Za-z]", "", row)) < 3


ADDRESS_LIKE = re.compile(r"\bJALAN\b|\bJLN\b|\bLOT\b|\bNO\s?[.:]?\s?\d|\bTAMAN\b|\d{5}\s|,\s*$", re.I)


def extract_company(rows: list[str]) -> tuple[str, int]:
    top = rows[: max(8, len(rows) // 3)]
    cands = [(i, r) for i, r in enumerate(top)
             if not _is_header_noise(r) and not REG_NO.search(r) and not _find_date(r)
             and not ADDR_STOP.search(r)]
    pick = None
    for i, r in cands[:6]:
        if COMPANY_HINTS.search(r):
            pick = (i, r)
            break
    if pick is None:
        plain = [c for c in cands if not ADDRESS_LIKE.search(c[1])]
        pick = (plain or cands or [None])[0]
    if pick is None:
        return "", -1
    i, name = pick[0], pick[1].strip()
    # names that wrap onto a second line ("HOME MASTER HARDWARE &" / "ELECTRICAL")
    if re.search(r"(&|\bAND)$", name, re.I) and i + 1 < len(rows):
        return f"{name} {rows[i + 1].strip()}", i + 1
    return name, i


def extract_address(rows: list[str], company_idx: int) -> str:
    if company_idx < 0:
        return ""
    parts = []
    for r in rows[company_idx + 1: company_idx + 8]:
        if ADDR_STOP.search(r) or _find_date(r) or PHONE.search(r) and len(r) < 30:
            if parts:
                break
            continue
        if REG_NO.search(r) and not parts:
            continue  # company registration number line right below the name
        if _is_header_noise(r) and not re.search(r"\d", r):
            if parts:
                break
            continue
        parts.append(r.strip())
    return " ".join(parts)


MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def _valid_date(m: re.Match) -> bool:
    g = m.groups()
    if g[0]:
        d, mo, y = int(g[0]), int(g[1]), int(g[2])
    elif g[3]:
        d, mo, y = int(g[3]), MONTHS.index(g[4][:3].upper()) + 1, int(g[5])
    else:
        y, mo, d = int(g[6]), int(g[7]), int(g[8])
    y = y + 2000 if y < 100 else y
    return 1 <= d <= 31 and 1 <= mo <= 12 and 2010 <= y <= 2030


def _find_date(row: str) -> str:
    # v2: overlapping search. finditer() is non-overlapping, so an invalid match like
    # "19-18/01" in "REG#19-18/01/2018" consumed the characters of the real date.
    pos = 0
    while True:
        m = DATE_RE.search(row, pos)
        if not m:
            return ""
        if _valid_date(m):
            return m.group(0).strip()
        pos = m.start() + 1


def extract_date(rows: list[str]) -> str:
    # prefer a row labelled DATE, else the first valid date-looking string
    for r in rows:
        if re.search(r"DATE|TARIKH", r, re.I):
            d = _find_date(r)
            if d:
                return d
    for r in rows:
        d = _find_date(r)
        if d:
            return d
    return ""


def _amounts(s: str) -> list[str]:
    return [a.replace(",", ".") if a.count(",") == 1 and "." not in a else a.replace(",", "")
            for a in AMOUNT.findall(s)]


def extract_total(rows: list[str]) -> str:
    cands = []  # (priority, single_amount, -row index, amount)
    for i, r in enumerate(rows):
        if TOTAL_EXCLUDE.search(r):
            continue
        for pat, prio in TOTAL_KEYS:
            if pat.search(r):
                amts = _amounts(r)
                j = i + 1
                while not amts and j < min(len(rows), i + 3):  # value printed on a later row
                    amts = _amounts(rows[j]) if not TOTAL_EXCLUDE.search(rows[j]) else []
                    j += 1
                if amts:
                    # multi-amount rows are usually tax-summary tables, not the bill total
                    cands.append((prio, int(len(amts) == 1), -i, amts[-1]))
                break
    if cands:
        return max(cands)[3]
    # fallback: the bill total is usually printed more than once (total, due, card);
    # take the most repeated amount, larger value on ties
    allv = [a for r in rows if not re.search(r"CASH|CHANGE|TENDER", r, re.I) for a in _amounts(r)]
    if not allv:
        return ""
    return max(set(allv), key=lambda a: (allv.count(a), float(a)))


def extract_fields(rows: list[str]) -> dict:
    company, ci = extract_company(rows)
    return {
        "company": company,
        "date": extract_date(rows),
        "address": extract_address(rows, ci),
        "total": extract_total(rows),
    }
