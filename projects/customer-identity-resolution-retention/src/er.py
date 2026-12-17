"""Identity resolution on real person records: North Carolina voter registration
snapshots (NC State Board of Elections, public record).

System A = Alamance County active/inactive voters in the 2018-01-01 snapshot.
System B = Alamance County active/inactive voters in the 2026-01-01 snapshot.
The same person carries the same NCID in both, so NCID is the answer key. All
changes between the two systems are real (moves, marriages, phone changes,
corrections). NCID, voter_reg_num and registration date are NOT used for
matching; the model sees only what a CRM would hold: name, birth year
(snapshot year - age), sex, birth state, street address, city, ZIP and phone.
NCID is used only for threshold calibration (20% of people) and scoring (80%).

Privacy: names and addresses never leave data/raw; outputs hold only
hashed IDs and aggregate metrics.
"""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import splink.comparison_library as cl
import splink.comparison_level_library as cll
from splink import Linker, SettingsCreator, block_on
from splink.internals.duckdb.database_api import DuckDBAPI

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
MATCH = ["first_name", "midl_name", "last_name", "name_sufx_cd", "birth_year", "sex_code",
         "birth_place", "address", "house_num", "street_name", "res_city_desc", "zip_code", "phone"]


def hid(s):
    return hashlib.sha256(("ncsbe-demo|" + s).encode()).hexdigest()[:16]


def load_snapshot(path, year, tag):
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    d = d[d["status_cd"].isin(["A", "I"])].copy()
    d["birth_year"] = (year - pd.to_numeric(d["age"], errors="coerce")).astype("Int64").astype(str)
    d["address"] = (d["house_num"] + " " + d["street_dir"] + " " + d["street_name"] + " "
                    + d["street_type_cd"] + " " + d["unit_num"]).str.split().str.join(" ")
    d["phone"] = np.where(d["phone_num"].str.len() == 7, d["area_cd"] + d["phone_num"], "")
    d["zip_code"] = d["zip_code"].str[:5]
    d = d.replace({"": None, "<NA>": None})
    d["unique_id"] = tag + "_" + np.arange(len(d)).astype(str)
    d["source_dataset"] = tag
    return d[["unique_id", "source_dataset", "ncid", "registr_dt", "voter_reg_num"] + MATCH]


def load():
    a = load_snapshot(RAW / "county1_2018.tsv", 2018, "A2018")
    b = load_snapshot(RAW / "county1_2026.tsv", 2026, "B2026")
    h = pd.concat([a, b])["ncid"].drop_duplicates()
    split = {n: ("calib" if int(hashlib.md5(n.encode()).hexdigest(), 16) % 100 < 20 else "eval") for n in h}
    a["split"], b["split"] = a["ncid"].map(split), b["ncid"].map(split)
    return a, b


def true_pairs(a, b):
    t = a[["unique_id", "ncid"]].merge(b[["unique_id", "ncid"]], on="ncid", suffixes=("_l", "_r"))
    return set(zip(t["unique_id_l"], t["unique_id_r"]))


def scores(pred_pairs, truth):
    tp = len(pred_pairs & truth)
    p = tp / len(pred_pairs) if pred_pairs else 0.0
    r = tp / len(truth) if truth else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "true_links": len(truth), "predicted_links": len(pred_pairs), "correct_links": tp}


def deterministic(a, b):
    """Typical CRM merge key: exact first name + last name + birth year."""
    k = ["first_name", "last_name", "birth_year"]
    m = a.dropna(subset=k)[["unique_id"] + k].merge(b.dropna(subset=k)[["unique_id"] + k], on=k,
                                                       suffixes=("_l", "_r"))
    return set(zip(m["unique_id_l"], m["unique_id_r"]))


def one_to_one(preds, thr):
    """Greedy best-first one-to-one assignment: each record links to at most one
    record in the other system. Stops a weak edge from chaining two people."""
    e = preds[preds["match_probability"] >= thr].sort_values(
        ["match_weight", "unique_id_l", "unique_id_r"], ascending=[False, True, True], kind="mergesort")
    used_l, used_r, keep = set(), set(), []
    for l, r in zip(e["unique_id_l"].to_numpy(), e["unique_id_r"].to_numpy()):
        if l not in used_l and r not in used_r:
            used_l.add(l)
            used_r.add(r)
            keep.append((l, r))
    return set(keep)


def train_and_predict(a, b):
    settings = SettingsCreator(
        link_type="link_only",
        unique_id_column_name="unique_id",
        blocking_rules_to_generate_predictions=[
            block_on("first_name", "last_name"),
            block_on("last_name", "birth_year"),
            block_on("first_name", "birth_year", "sex_code"),
            block_on("phone"),
            block_on("address", "zip_code"),
            block_on("first_name", "midl_name", "birth_year"),
            block_on("substr(first_name,1,1)", "substr(last_name,1,3)", "birth_year"),
            "l.first_name = r.first_name and l.birth_year = r.birth_year and l.last_name = r.midl_name",
        ],
        comparisons=[
            cl.NameComparison("first_name").configure(term_frequency_adjustments=True),
            # last name: married/maiden-name changes are the hardest real case.
            # NC voters often move the maiden name into the middle-name field.
            cl.CustomComparison(
                output_column_name="last_name",
                comparison_levels=[
                    cll.NullLevel("last_name"),
                    cll.ExactMatchLevel("last_name", term_frequency_adjustments=True),
                    cll.JaroWinklerLevel("last_name", 0.92),
                    cll.CustomLevel("last_name_l = midl_name_r OR midl_name_l = last_name_r",
                                    "maiden name moved to middle name"),
                    cll.CustomLevel("contains(last_name_l, last_name_r) OR contains(last_name_r, last_name_l)",
                                    "one surname contains the other (hyphenated)"),
                    cll.ElseLevel(),
                ]),
            cl.CustomComparison(
                output_column_name="midl_name",
                comparison_levels=[
                    cll.NullLevel("midl_name"),
                    cll.ExactMatchLevel("midl_name"),
                    cll.CustomLevel("substr(midl_name_l,1,1) = substr(midl_name_r,1,1)", "initial match"),
                    cll.ElseLevel(),
                ]),
            cl.CustomComparison(
                output_column_name="birth_year",
                comparison_levels=[
                    cll.NullLevel("birth_year"),
                    cll.ExactMatchLevel("birth_year"),
                    cll.CustomLevel("abs(try_cast(birth_year_l as int) - try_cast(birth_year_r as int)) <= 1",
                                    "within 1 year"),
                    cll.ElseLevel(),
                ]),
            cl.ExactMatch("sex_code"),
            cl.ExactMatch("birth_place").configure(term_frequency_adjustments=True),
            cl.LevenshteinAtThresholds("address", [2, 5]),
            cl.ExactMatch("zip_code").configure(term_frequency_adjustments=True),
            cl.ExactMatch("phone"),
            cl.ExactMatch("name_sufx_cd"),
        ],
        retain_intermediate_calculation_columns=False,
    )
    db = DuckDBAPI()
    cols = ["unique_id", "source_dataset"] + MATCH
    linker = Linker([db.register(a[cols].copy(), dataset_display_name="A2018"),
                     db.register(b[cols].copy(), dataset_display_name="B2026")], settings)
    linker.training.estimate_probability_two_random_records_match(
        [block_on("first_name", "last_name", "birth_year")], recall=0.8)
    linker.training.estimate_u_using_random_sampling(max_pairs=5e6, seed=42)
    for br in (block_on("first_name", "last_name"), block_on("birth_year", "zip_code"), block_on("phone")):
        linker.training.estimate_parameters_using_expectation_maximisation(br)
    p = linker.inference.predict(threshold_match_probability=0.01).as_pandas_dataframe()
    linker.misc.save_model_to_json(str(OUT / "splink_model.json"), overwrite=True)
    return p[["unique_id_l", "unique_id_r", "match_weight", "match_probability"]]


def restrict(pairs, ids):
    return {(l, r) for l, r in pairs if l in ids}


def main():
    a, b = load()
    truth = true_pairs(a, b)
    preds = train_and_predict(a, b)
    # Splink may emit B on the left; normalise so A2018 is always left
    swap = preds["unique_id_l"].str.startswith("B2026")
    preds.loc[swap, ["unique_id_l", "unique_id_r"]] = preds.loc[swap, ["unique_id_r", "unique_id_l"]].to_numpy()

    cal_ids = set(a.loc[a["split"] == "calib", "unique_id"])
    ev_ids = set(a.loc[a["split"] == "eval", "unique_id"])
    t_cal, t_ev = restrict(truth, cal_ids), restrict(truth, ev_ids)

    sweep = []
    for thr in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]:
        sweep.append({"threshold": thr, **scores(restrict(one_to_one(preds, thr), cal_ids), t_cal)})
    sweep = pd.DataFrame(sweep)
    thr = float(sweep.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]["threshold"])

    links = one_to_one(preds, thr)

    # household guard: a linked pair whose first names differ (Jaro-Winkler < t)
    # AND whose birth years differ by more than d years is usually a spouse,
    # parent or child at the same address. Choose (t, d) on CALIBRATION links
    # only: flag as many wrong links as possible while flagging no correct one.
    ai, bi = a.set_index("unique_id"), b.set_index("unique_id")
    lk = pd.DataFrame(sorted(links), columns=["l", "r"])
    lk["fa"], lk["fb"] = ai.loc[lk["l"], "first_name"].fillna("").to_numpy(), bi.loc[lk["r"], "first_name"].fillna("").to_numpy()
    lk["by_gap"] = (pd.to_numeric(ai.loc[lk["l"], "birth_year"], errors="coerce").to_numpy()
                    - pd.to_numeric(bi.loc[lk["r"], "birth_year"], errors="coerce").to_numpy())
    lk["by_gap"] = lk["by_gap"].abs().fillna(0)
    lk["jw"] = duckdb.sql("select jaro_winkler_similarity(fa, fb) j from lk").df()["j"].to_numpy()
    lk["correct"] = [p in truth for p in zip(lk["l"], lk["r"])]
    lk["calib"] = lk["l"].isin(cal_ids)
    grid = []
    for t in (0.7, 0.8, 0.9):
        for d in (1, 2, 3):
            g = lk["calib"] & (lk["jw"] < t) & (lk["by_gap"] > d)
            grid.append({"jw_below": t, "birth_year_gap_over": d, "flag_wrong": int((g & ~lk["correct"]).sum()),
                         "flag_right": int((g & lk["correct"]).sum())})
    grid = pd.DataFrame(grid)
    ok = grid[grid["flag_right"] == 0].sort_values("flag_wrong", ascending=False)
    t_g, d_g = (float(ok.iloc[0]["jw_below"]), int(ok.iloc[0]["birth_year_gap_over"])) if len(ok) else (0.0, 99)
    guarded = (lk["jw"] < t_g) & (lk["by_gap"] > d_g)
    links_raw = links
    links = set(zip(lk.loc[~guarded, "l"], lk.loc[~guarded, "r"]))
    det = deterministic(a, b)
    # "hard" people: something in name or address changed between systems
    tl = pd.DataFrame(sorted(t_ev), columns=["l", "r"])
    chg = lambda c: (ai.loc[tl["l"], c].to_numpy() != bi.loc[tl["r"], c].to_numpy())
    tl["name_changed"] = chg("last_name") | chg("first_name")
    tl["address_changed"] = chg("address")
    tl["phone_changed"] = chg("phone")
    hard = set(map(tuple, tl.loc[tl["name_changed"] | tl["address_changed"], ["l", "r"]].to_numpy()))

    def recall_on(sub, pred):
        return round(len(sub & pred) / len(sub), 4) if sub else None

    pe, de = restrict(links, ev_ids), restrict(det, ev_ids)
    sub = lambda m: set(map(tuple, tl.loc[m, ["l", "r"]].to_numpy()))
    res = {
        "source": "NCSBE VR_Snapshot_20180101 and VR_Snapshot_20260101, Alamance County, active+inactive",
        "records_A_2018": int(len(a)), "records_B_2026": int(len(b)),
        "true_links_total": len(truth),
        "A_people_with_no_B_record": int(len(a) - len({l for l, _ in truth})),
        "candidate_pairs_scored": int(len(preds)),
        "threshold_from_calibration": thr,
        "eval_true_links": len(t_ev),
        "eval_share_name_changed": round(float(tl["name_changed"].mean()), 4),
        "eval_share_address_changed": round(float(tl["address_changed"].mean()), 4),
        "deterministic_eval": scores(de, t_ev),
        "probabilistic_eval_before_household_guard": scores(restrict(links_raw, ev_ids), t_ev),
        "household_guard": {"chosen_on_calibration": {"first_name_jw_below": t_g, "birth_year_gap_over": d_g},
                            "calibration_grid": grid.to_dict(orient="records"),
                            "eval_links_sent_to_review": int((guarded & ~lk["calib"]).sum()),
                            "of_which_wrong": int((guarded & ~lk["calib"] & ~lk["correct"]).sum())},
        "probabilistic_eval": scores(pe, t_ev),
        "recall_on_changed_records": {
            "people_with_name_or_address_change": len(hard),
            "deterministic": recall_on(hard, de), "probabilistic": recall_on(hard, pe)},
        "recall_by_change_type_probabilistic": {
            "name_changed": recall_on(sub(tl["name_changed"]), pe),
            "address_changed": recall_on(sub(tl["address_changed"]), pe),
            "nothing_changed": recall_on(sub(~tl["name_changed"] & ~tl["address_changed"]), pe)},
        "recall_by_change_type_deterministic": {
            "name_changed": recall_on(sub(tl["name_changed"]), de),
            "address_changed": recall_on(sub(tl["address_changed"]), de)},
    }

    # wrong links that agree on first, middle, last name, birth year and sex are
    # plausibly the same human holding two NCIDs (an answer-key error, not a model error)
    wrong = [p for p in pe if p not in t_ev]
    if wrong:
        w = pd.DataFrame(wrong, columns=["l", "r"])
        same = np.ones(len(w), bool)
        for c in ["first_name", "midl_name", "last_name", "birth_year", "sex_code"]:
            same &= (ai.loc[w["l"], c].fillna("").to_numpy() == bi.loc[w["r"], c].fillna("").to_numpy())
        # audit with fields the model never saw: same registration date or same
        # county registration number => same registration, so same person
        reg = ((ai.loc[w["l"], "registr_dt"].fillna("x").to_numpy() == bi.loc[w["r"], "registr_dt"].fillna("y").to_numpy())
               | (ai.loc[w["l"], "voter_reg_num"].fillna("x").to_numpy() == bi.loc[w["r"], "voter_reg_num"].fillna("y").to_numpy()))
        confirmed = same & reg
        res["eval_wrong_links"] = {"count": len(w), "identical_full_name_birth_year_sex": int(same.sum()),
                                   "of_those_same_registration_date_or_number": int(confirmed.sum())}
        status26 = pd.read_csv(RAW / "county1_2026.tsv", sep="\t", dtype=str, keep_default_na=False,
                               quoting=3, usecols=["ncid", "status_cd"])
        still_active = set(status26.loc[status26["status_cd"].isin(["A", "I"]), "ncid"])
        old_ids = ai.loc[w.loc[same, "l"], "ncid"]
        res["eval_wrong_links"]["of_identical_2018_registration_no_longer_active_in_2026"] = int(
            (~old_ids.isin(still_active)).sum())
        adj_truth = t_ev | set(map(tuple, w.loc[confirmed, ["l", "r"]].to_numpy()))
        res["probabilistic_eval_adjudicated_key"] = scores(pe, adj_truth)
        res["deterministic_eval_adjudicated_key"] = scores(de, adj_truth)

    # golden record enrichment: phone is the field most often missing
    lk = pd.DataFrame(sorted(links), columns=["l", "r"])
    pa, pb = ai.loc[lk["l"], "phone"].to_numpy(), bi.loc[lk["r"], "phone"].to_numpy()
    a_missing = pd.isna(pa)
    res["golden_record"] = {
        "linked_people": int(len(lk)),
        "A_records_missing_phone": int(a_missing.sum()),
        "phone_filled_from_B": int((a_missing & ~pd.isna(pb)).sum()),
        "address_updated_to_newer_value": int((ai.loc[lk["l"], "address"].to_numpy()
                                              != bi.loc[lk["r"], "address"].to_numpy()).sum()),
    }
    band = preds[(preds["match_probability"] >= 0.5) & (preds["match_probability"] < thr)]
    res["review_queue_pairs"] = int(len(band)) + int(guarded.sum())
    # how much of what auto-merge misses does the review queue catch?
    band_pairs = set(zip(band["unique_id_l"], band["unique_id_r"]))
    nm = sub(tl["name_changed"])
    missed = nm - pe
    res["name_change_review_queue"] = {
        "name_changed_true_links_eval": len(nm), "auto_merged": len(nm & pe),
        "missed_by_auto_merge": len(missed), "found_in_review_queue": len(missed & band_pairs),
        "recall_auto_plus_review": round(len(nm & (pe | band_pairs)) / len(nm), 4)}

    hashed = lambda s: s.map(lambda x: hid(x))
    out_links = pd.DataFrame(sorted(links), columns=["id_2018", "id_2026"])
    out_links["person_2018"] = hashed(ai.loc[out_links["id_2018"], "ncid"].reset_index(drop=True))
    out_links["person_2026"] = hashed(bi.loc[out_links["id_2026"], "ncid"].reset_index(drop=True))
    out_links["correct"] = out_links["person_2018"] == out_links["person_2026"]
    out_links.to_csv(OUT / "links_hashed.csv", index=False)
    sweep.to_csv(OUT / "threshold_sweep_calibration.csv", index=False)
    (OUT / "er_metrics.json").write_text(json.dumps(res, indent=2))
    print(sweep.to_string())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
