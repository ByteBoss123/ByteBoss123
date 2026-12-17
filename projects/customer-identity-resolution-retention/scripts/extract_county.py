"""Stream one county out of an NCSBE VR_Snapshot zip (UTF-16LE, tab-delimited,
sorted by county) without unpacking the 12-17 GB text file.
Keeps only the columns used for matching; race, ethnicity and party are dropped.

usage: python extract_county.py VR_Snapshot_YYYYMMDD.zip out.tsv COUNTY_ID
"""
import io
import sys
import zipfile

KEEP = ["snapshot_dt", "county_id", "ncid", "status_cd", "last_name", "first_name", "midl_name",
        "name_sufx_cd", "house_num", "street_dir", "street_name", "street_type_cd", "unit_num",
        "res_city_desc", "zip_code", "area_cd", "phone_num", "sex_code", "age", "birth_place",
        "registr_dt", "voter_reg_num", "voter_status_reason_desc"]  # last two: answer-key audit only, never matched on


def main(zpath, out, county):
    with zipfile.ZipFile(zpath) as z, open(out, "w", encoding="utf-8") as f:
        name = z.namelist()[0]
        with z.open(name) as raw:
            txt = io.TextIOWrapper(raw, encoding="utf-16-le", newline="")
            header = txt.readline().lstrip("\ufeff").rstrip("\r\n").split("\t")
            idx = [header.index(c) for c in KEEP]
            ci = header.index("county_id")
            f.write("\t".join(KEEP) + "\n")
            found, n = False, 0
            for line in txt:
                p = line.rstrip("\r\n").split("\t")
                if p[ci].strip() == county:
                    found = True
                    f.write("\t".join(p[i].strip() for i in idx) + "\n")
                    n += 1
                elif found:
                    break
    print(out, n, "rows")


if __name__ == "__main__":
    main(*sys.argv[1:4])
