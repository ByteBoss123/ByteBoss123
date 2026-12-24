"""Read the CMS Star Ratings tables into tidy frames: one row per contract, year and measure."""
from __future__ import annotations
import csv
import re
from pathlib import Path

import pandas as pd

YEARS = (2024, 2025, 2026, 2027)
CAHPS = ["Getting Needed Care", "Getting Appointments and Care Quickly", "Customer Service",
         "Rating of Health Care Quality", "Rating of Health Plan", "Care Coordination",
         "Rating of Drug Plan", "Getting Needed Prescription Drugs"]


def read_csv(path: Path) -> list[list[str]]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return [[c.strip() for c in r] for r in csv.reader(text.splitlines())]


def clean(name: str) -> str:
    """'C08: Care for Older Adults – Medication Review' -> 'Care for Older Adults - Medication Review'"""
    name = re.sub(r"^[CD]\d+:\s*", "", name)
    name = re.sub(r"\s*[\u2013\u2014\x96-]\s+", " - ", name)
    return re.sub(r"\s+", " ", name).strip()


def find(d: Path, key: str) -> Path:
    hits = [p for p in d.iterdir() if f"Data Table - {key}" in p.name]
    if len(hits) != 1:
        raise FileNotFoundError(f"{key} in {d}: {hits}")
    return hits[0]


def wide(path: Path, year: int, value: str) -> pd.DataFrame:
    r = read_csv(path)
    heads = r[2]
    out = []
    for row in r[4:]:
        if not row or not re.fullmatch(r"[A-Z]\d{4}", row[0]):
            continue
        for h, v in zip(heads[5:], row[5:]):
            if h:
                out.append((year, row[0], row[1], row[2], row[4], h[0], h.split(":")[0], clean(h), v))
    return pd.DataFrame(out, columns=["year", "contract", "org_type", "name", "parent", "part", "code", "measure", value])


def number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[%$,]", "", regex=True).str.strip(), errors="coerce")


def load_measures(root: Path) -> pd.DataFrame:
    frames = []
    for y in YEARS:
        a = wide(find(root / str(y), "Measure Data"), y, "score_raw")
        b = wide(find(root / str(y), "Measure Stars"), y, "star_raw")[["contract", "code", "star_raw"]]
        frames.append(a.merge(b, on=["contract", "code"], how="outer", validate="1:1"))
    m = pd.concat(frames, ignore_index=True)
    m["score"], m["star"] = number(m.score_raw), number(m.star_raw)
    m["is_cahps"] = m.measure.isin(CAHPS)
    return m


def load_summary(root: Path) -> pd.DataFrame:
    frames = []
    for y in YEARS:
        p = find(root / str(y), "Summary Rating")
        if p.suffix == ".xlsx":
            rows = pd.read_excel(p, header=None, dtype=str).fillna("").values.tolist()
        else:
            rows = read_csv(p)
        for r in rows:
            r = [str(c).strip() for c in r]
            if re.fullmatch(r"[A-Z]\d{4}", r[0]):
                frames.append((y, r[0], r[5], r[6], r[7], r[8], r[9], r[10]))
    s = pd.DataFrame(frames, columns=["year", "contract", "snp", "disaster_prev", "disaster_cur", "part_c", "part_d", "overall"])
    for c in ("disaster_prev", "disaster_cur", "part_c", "part_d", "overall"):
        s[c] = number(s[c])
    return s


def load_cai(root: Path, year: int = 2027) -> pd.DataFrame:
    rows = [(r[0], r[8], r[4] == "Yes") for r in read_csv(find(root / str(year), "CAI")) if re.fullmatch(r"[A-Z]\d{4}", r[0])]
    c = pd.DataFrame(rows, columns=["contract", "overall_fac", "puerto_rico"])
    c["overall_fac"] = number(c.overall_fac)
    return c


def load_cut_points(root: Path, year: int = 2027) -> pd.DataFrame:
    """Lowest (or, for lower-is-better measures, highest) score that earns each star.

    Part D cut points are published separately for MA-PD and PDP contracts; the MA-PD rows are kept."""
    out = []
    for part in ("C", "D"):
        r = read_csv(find(root / str(year), f"Part {part} Cut"))
        heads = next(x for x in r if sum(bool(re.match(r"[CD]\d+:", c)) for c in x) > 5)
        for row in r:
            tag = " ".join(row[:2]).replace(" ", "").lower()
            k = re.search(r"([1-5])star", tag)
            if not k or (part == "D" and "pdp" in tag.replace("ma-pd", "").replace("mapd", "")):
                continue
            for h, v in zip(heads, row):
                if re.match(r"[CD]\d+:", h) and v:
                    nums = [float(z) for z in re.findall(r"-?\d+(?:\.\d+)?", v)]
                    lower = v.strip().startswith(("<=", ">")) and not v.strip().startswith(">=")
                    out.append((h.split(":")[0], clean(h), int(k[1]), v, nums, lower))
    return pd.DataFrame(out, columns=["code", "measure", "star", "rule", "nums", "_l"])
