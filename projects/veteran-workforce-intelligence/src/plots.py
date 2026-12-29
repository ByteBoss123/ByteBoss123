import json, os, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__)); REP=os.path.join(HERE,"..","reports")
p1=json.load(open(f"{REP}/results_part1.json")); p2=json.load(open(f"{REP}/results_part2.json"))
NAVY="#1f3864"; GREY="#9aa5b1"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})

# 1. Employment ratio by age band
age=pd.read_csv(f"{REP}/employment_by_age.csv")
fig,ax=plt.subplots(figsize=(7,3.4))
x=np.arange(len(age)); w=0.38
ax.bar(x-w/2, age.veteran_emp_ratio*100, w, yerr=age.veteran_emp_ratio_se*196, color=NAVY, label="Veteran", capsize=3)
ax.bar(x+w/2, age.non_veteran_emp_ratio*100, w, yerr=age.non_veteran_emp_ratio_se*196, color=GREY, label="Non-veteran", capsize=3)
ax.set_xticks(x); ax.set_xticklabels(age.age_band); ax.set_ylabel("Employed, % of population")
ax.set_title("Veterans lead clearly only at 18-24; elsewhere they are level or slightly behind\n(error bars: 95% CI from ACS replicate weights)", loc="left")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{REP}/employment_by_age.png", dpi=150); plt.close(fig)

# 2. Crude vs age-standardised
s=p1["age_standardised"]
fig,ax=plt.subplots(figsize=(5.6,2.8))
r=s["robustness_excluding_18_24"]
labels=["Veteran\ncrude","Non-veteran\ncrude","Veteran\nage-std.","Veteran\nage-std.,\nexcl. 18-24","Non-veteran\nage-std.,\nexcl. 18-24"]
vals=[s["veteran_crude_emp_ratio"]*100, s["non_veteran_crude_emp_ratio"]*100, s["veteran_standardised_to_non_veteran_age_mix"]*100, r["veteran_standardised"]*100, r["non_veteran_standardised"]*100]
bars=ax.bar(labels, vals, color=[GREY,GREY,NAVY,NAVY,GREY]); ax.set_ylim(70,80); ax.tick_params(axis="x", labelsize=8); ax.set_ylabel("Employed, % of population")
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2, v+0.15, f"{v:.1f}%", ha="center", fontsize=9)
ax.set_title("The age-adjusted veteran advantage disappears without the thin 18-24 band", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(f"{REP}/age_standardised.png", dpi=150); plt.close(fig)

# 3. Industry representation
sec=pd.read_csv(f"{REP}/industry_representation.csv").sort_values("representation_index")
NAMES={"ADM":"Public administration","UTL":"Utilities","TRN":"Transport & warehousing","EXT":"Mining & extraction",
 "MFG":"Manufacturing","CON":"Construction","PRF":"Professional services","WHL":"Wholesale trade","INF":"Information",
 "RET":"Retail trade","SRV":"Other services","FIN":"Finance & insurance","MED":"Health care","AGR":"Agriculture",
 "EDU":"Education","ENT":"Arts, entertainment & food","SCA":"Social assistance"}
sec["name"]=sec.sector.map(NAMES).fillna(sec.sector)
colors=[NAVY if s=="INF" else GREY for s in sec.sector]
fig,ax=plt.subplots(figsize=(7,4.4))
ax.barh(sec.name, sec.representation_index, color=colors)
ax.axvline(1.0, color="black", lw=0.8)
ax.set_xlabel("Veteran share of the sector ÷ veteran share of all employment")
ax.set_title("Where the veteran workforce already is\n(Information, highlighted, sits just below parity at 0.94x)", loc="left")
fig.tight_layout(); fig.savefig(f"{REP}/industry_representation.png", dpi=150); plt.close(fig)

# 4. Raw vs adjusted wage gap
e=p2["earnings"]; adj=e["adjusted_log_wage_premium"]
fig,ax=plt.subplots(figsize=(5.6,2.8))
vals=[e["raw_median_gap_pct"], adj["pct_effect"]]
bars=ax.bar(["Raw median gap","After age, sex,\neducation, state"], vals, color=[GREY,NAVY])
ax.errorbar(1, adj["pct_effect"], yerr=[[adj["pct_effect"]-adj["ci95_pct"][0]],[adj["ci95_pct"][1]-adj["pct_effect"]]], fmt="none", ecolor="black", capsize=4)
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2, v+0.4, f"+{v:.1f}%", ha="center")
ax.set_ylabel("Veteran wage premium, %"); ax.set_ylim(0,22)
ax.set_title("Most of the veteran earnings advantage is composition, not service", loc="left")
fig.tight_layout(); fig.savefig(f"{REP}/wage_gap.png", dpi=150); plt.close(fig)

# 5. Employment by VA disability rating
d=pd.DataFrame(p2["va_service_connected_disability"]["employment_ratio_by_rating"])
d=d[d.label!="Not reported"]
fig,ax=plt.subplots(figsize=(6.4,3))
ax.bar(d.label.str.replace(" percent","%"), d.emp_ratio*100, color=[NAVY if "70" in l else GREY for l in d.label])
ax.set_ylabel("Employed, % of veterans"); ax.set_ylim(0,90)
ax.set_title("Employment holds up to a 60% rating, then drops sharply", loc="left")
plt.xticks(rotation=12, ha="right", fontsize=8); fig.tight_layout(); fig.savefig(f"{REP}/va_disability.png", dpi=150); plt.close(fig)
print("charts written")
