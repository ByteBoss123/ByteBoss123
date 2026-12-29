"""Talent pipeline and retention by industry, from BLS JOLTS."""
import pandas as pd, numpy as np, json, os
HERE=os.path.dirname(os.path.abspath(__file__)); RAW=os.path.join(HERE,"..","data_raw"); REP=os.path.join(HERE,"..","reports")
os.makedirs(REP, exist_ok=True)

ser=pd.read_csv(f"{RAW}/jt.series", sep="\t", dtype=str)
ser.columns=[c.strip() for c in ser.columns]
for c in ser.columns: ser[c]=ser[c].str.strip()
ind=pd.read_csv(f"{RAW}/jt.industry", sep="\t", dtype=str)
ind.columns=[c.strip() for c in ind.columns]
for c in ind.columns: ind[c]=ind[c].str.strip()

dat=pd.read_csv(f"{RAW}/jt.data.1.AllItems", sep="\t", dtype=str)
dat.columns=[c.strip() for c in dat.columns]
for c in ["series_id","year","period","value"]: dat[c]=dat[c].str.strip()
dat["value"]=pd.to_numeric(dat["value"], errors="coerce")
dat["year"]=dat["year"].astype(int)
dat=dat[dat.period.str.startswith("M") & (dat.period!="M13")]
dat["month"]=dat.period.str[1:].astype(int)

# National, seasonally adjusted, all size classes, total US
keep=ser[(ser.seasonal=="S") & (ser.state_code=="00") & (ser.area_code=="00000") & (ser.sizeclass_code=="00")]
keep=keep[keep.dataelement_code.isin(["JO","HI","QU","LD","TS"])]
m=dat.merge(keep[["series_id","industry_code","dataelement_code","ratelevel_code"]], on="series_id")
m=m.merge(ind[["industry_code","industry_text","display_level"]], on="industry_code")
m["date"]=pd.to_datetime(dict(year=m.year, month=m.month, day=1))
latest=m.date.max()
print("latest month:", latest.date(), "| rows:", len(m))

# ---- latest 12 months, rates ------------------------------------------------
win=m[(m.date > latest - pd.DateOffset(months=12)) & (m.ratelevel_code=="R")]
rates=win.pivot_table(index=["industry_code","industry_text"], columns="dataelement_code",
                      values="value", aggfunc="mean").reset_index()
rates=rates.rename(columns={"JO":"openings_rate","HI":"hires_rate","QU":"quits_rate",
                            "LD":"layoffs_rate","TS":"separations_rate"})

# Levels, to get competition per hire
winL=m[(m.date > latest - pd.DateOffset(months=12)) & (m.ratelevel_code=="L")]
lv=winL.pivot_table(index="industry_code", columns="dataelement_code", values="value", aggfunc="mean").reset_index()
lv=lv.rename(columns={"JO":"openings_k","HI":"hires_k","QU":"quits_k"})
t=rates.merge(lv[["industry_code","openings_k","hires_k","quits_k"]], on="industry_code")
t["openings_per_hire"]=t.openings_k/t.hires_k
t["quits_share_of_separations"]=t.quits_rate/t.separations_rate
t["window"]=f"{(latest - pd.DateOffset(months=11)).date()} to {latest.date()}"

# ---- join to veteran representation ----------------------------------------
VET={"900000":("ADM",3.005),"480099":("UTL+TRN",1.78),"300000":("MFG",1.316),"230000":("CON",1.137),
     "540099":("PRF",1.065),"420000":("WHL",1.033),"510000":("INF",0.939),"440000":("RET",0.734),
     "810000":("SRV",0.732),"520000":("FIN",0.732),"620000":("MED",0.697),"610000":("EDU",0.603),
     "700000":("ENT",0.502)}
t["acs_sector"]=t.industry_code.map(lambda c: VET.get(c,(None,None))[0])
t["veteran_representation_index"]=t.industry_code.map(lambda c: VET.get(c,(None,None))[1])
# UTL+TRN is the employment-weighted blend of utilities (1.914) and transport (1.674)
out=t[t.veteran_representation_index.notna()].copy().sort_values("veteran_representation_index", ascending=False)
cols=["industry_text","acs_sector","veteran_representation_index","openings_rate","hires_rate",
      "quits_rate","layoffs_rate","openings_per_hire","quits_share_of_separations"]
out[cols].round(3).to_csv(f"{REP}/pipeline_by_industry.csv", index=False)
print(out[cols].round(2).to_string(index=False))

# ---- trend: hires and quits since 2019 -------------------------------------
tr=m[(m.ratelevel_code=="R") & (m.dataelement_code.isin(["HI","QU","JO"])) & (m.year>=2019)]
tr=tr[tr.industry_code.isin(["000000","510000","480099","900000"])]
tr.pivot_table(index="date", columns=["industry_text","dataelement_code"], values="value")\
  .round(2).to_csv(f"{REP}/pipeline_trend.csv")

res={"source":"BLS JOLTS, national, seasonally adjusted",
     "window":t.window.iloc[0], "latest_month":str(latest.date()),
     "note":"Rates are monthly, as a percent of employment. openings_per_hire = average job openings / average hires.",
     "veteran_representation_index":"from the ACS 2023 PUMS analysis in projects/veteran-workforce-intelligence; UTL+TRN is the employment-weighted blend of utilities and transportation",
     "industries":out[cols].round(3).to_dict("records")}
json.dump(res, open(f"{REP}/results.json","w"), indent=2)
