"""Field-level evaluation metrics for key-information extraction.

Two views of correctness per field:
  - exact: normalised exact match (the number that matters for automation:
    a downstream workflow either gets the right value or it doesn't)
  - sim:   1 - normalised Levenshtein distance (partial credit; shows whether
    errors are near-misses from OCR character noise or wholesale wrong picks)

Normalisation rules are field-aware:
  - text fields: uppercase, all whitespace removed (the PP-OCR recognizer drops
    inter-word spaces on English text, and spacing is not semantically meaningful
    for matching a vendor or address string)
  - date: parsed to (day, month, 4-digit year) so 12/01/2019 == 12-01-19
  - total: compared as a number rounded to 2 decimals
"""
from __future__ import annotations

import re

MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def norm_text(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").upper())


def norm_date(s: str):
    s = (s or "").upper().strip()
    m = re.search(r"(20\d{2})[/\-.](\d{1,2})[/\-.](\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        return (d, mo, y)
    m = re.search(r"(\d{1,2})\s?[/\-.]\s?(\d{1,2})\s?[/\-.]\s?(\d{4}|\d{2})", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return (d, mo, y + 2000 if y < 100 else y)
    m = re.search(r"(\d{1,2})\s?[-/ ]?\s?([A-Z]{3})[A-Z]*\s?[-/ ,]?\s?(\d{4}|\d{2})", s)
    if m and m.group(2) in MONTHS:
        y = int(m.group(3))
        return (int(m.group(1)), MONTHS[m.group(2)], y + 2000 if y < 100 else y)
    return norm_text(s) or None


def norm_total(s: str):
    s = re.sub(r"[^\d.,]", "", s or "")
    if not s:
        return None
    if s.count(",") == 1 and "." not in s:
        s = s.replace(",", ".")
    s = s.replace(",", "")
    try:
        return round(float(s), 2)
    except ValueError:
        return None


NORMALIZERS = {"company": norm_text, "address": norm_text, "date": norm_date, "total": norm_total}


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def field_scores(field: str, pred: str, gold: str) -> tuple[int, float]:
    n = NORMALIZERS[field]
    p, g = n(pred), n(gold)
    exact = int(p is not None and p == g)
    a, b = norm_text(pred), norm_text(gold)
    sim = 1.0 if not a and not b else 1 - levenshtein(a, b) / max(len(a), len(b))
    return exact, (1.0 if exact else sim)
