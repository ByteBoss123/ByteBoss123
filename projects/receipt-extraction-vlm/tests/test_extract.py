"""Unit tests for the rule extractor, metrics and VLM reply parsing (no OCR, fast)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docextract.extract import extract_date, extract_fields, extract_total
from docextract.metrics import field_scores, norm_date, norm_total
from docextract.ocr import Token, group_rows
from docextract.vlm import parse_fields

ROWS = [
    "tan woon yann",                       # handwritten note above the header
    "HOME MASTER HARDWARE &",
    "ELECTRICAL",
    "(CO.REG:933109-X)",
    "NO.113G & 115G, JALAN SETIA GEMBILANG",
    "40170 SHAH ALAM",
    "TEL: 03-3362 4137",
    "Date: 09/01/2019 8:01PM",
    "TOTAL QTY: 2 4.60",
    "TOTAL TAX : 0.28",
    "TOTAL SALES (INCLUSIVE OF GST) : 4.90",
    "CASH : 10.00",
    "CHANGE : 5.10",
    "TOTAL : 4.60 0.28",                   # GST summary table at the bottom
]


def test_full_receipt():
    f = extract_fields(ROWS)
    assert f["company"] == "HOME MASTER HARDWARE & ELECTRICAL"
    assert f["address"] == "NO.113G & 115G, JALAN SETIA GEMBILANG 40170 SHAH ALAM"
    assert f["date"] == "09/01/2019"
    assert f["total"] == "4.90"


def test_date_rejects_address_numbers():
    assert extract_date(["NO 43-45-47G, TAMAN SEJATI", "18/03/2018 10:43"]) == "18/03/2018"


def test_total_on_next_row():
    assert extract_total(["TOTAL SALES (INCLUSIVE OF GST) :", "32.70", "TOTAL : 0.00 0.00"]) == "32.70"


def test_total_rounded_wins():
    assert extract_total(["TOTAL RM33.92", "ROUNDING ADJ -0.02", "TOTAL ROUNDED RM 33.90"]) == "33.90"


def test_metric_normalisation():
    assert norm_date("12-01-19") == norm_date("12/01/2019") == (12, 1, 2019)
    assert norm_date("25 DEC 2018") == (25, 12, 2018)
    assert norm_total("RM 1,234.50") == 1234.5
    assert field_scores("company", "MR D.I.Y.(JOHOR)SDNBHD", "MR D.I.Y. (JOHOR) SDN BHD")[0] == 1
    assert field_scores("total", "9", "9.00")[0] == 1
    assert field_scores("total", "", "9.00") == (0, 0.0)


def test_group_rows_orders_tokens():
    toks = [Token("B", 50, 10, 60, 20), Token("A", 0, 11, 10, 21), Token("C", 0, 40, 10, 50)]
    assert group_rows(toks) == ["A B", "C"]


def test_vlm_reply_parsing():
    reply = '```json\n{"company": "ABC", "date": "01/02/2019", "address": null, "total": 9.5}\n```'
    assert parse_fields(reply) == {"company": "ABC", "date": "01/02/2019", "address": "", "total": "9.5"}
    assert parse_fields("no json here") == {"company": "", "date": "", "address": "", "total": ""}


def test_date_glued_to_time_and_overlapping():
    assert extract_date(["ORD#50-REG#19-18/01/201810:27:03"]) == "18/01/2018"
    assert extract_date(["03Mar201818:22"]) == "03Mar2018"
