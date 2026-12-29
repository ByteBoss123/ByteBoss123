import pandas as pd, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__)); REP=os.path.join(HERE,"..","reports")
d=pd.read_csv(f"{REP}/pipeline_by_industry.csv")
NAVY="#1f3864"; GREY="#9aa5b1"; RED="#a4303f"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})

fig,ax=plt.subplots(figsize=(7.4,4.6))
sizes=(d.hires_rate*55)
colors=[NAVY if s=="INF" else (RED if s in ("ADM","UTL+TRN") else GREY) for s in d.acs_sector]
ax.scatter(d.veteran_representation_index, d.quits_rate, s=sizes, c=colors, alpha=.85, edgecolors="white", linewidths=1)
for _,r in d.iterrows():
    ax.annotate(r.acs_sector, (r.veteran_representation_index, r.quits_rate),
                textcoords="offset points", xytext=(0,-14), ha="center", fontsize=7.5)
ax.axvline(1.0, color="black", lw=.7, ls=":"); ax.set_ylim(0.45, 4.35)
ax.set_xlabel("Veteran representation index  (1.0 = share of all employment)")
ax.set_ylabel("Monthly quits rate, % of employment")
ax.set_title("Veteran-dense sectors sit at opposite ends of mobility\n"
             "Government holds 3x its share of veterans but almost none move; transport and utilities hold 1.8x and churn\n"
             "(bubble size = hires rate; Information in navy)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(f"{REP}/veteran_density_vs_mobility.png", dpi=150); plt.close(fig)

fig,ax=plt.subplots(figsize=(7,3.8))
d2=d.sort_values("quits_share_of_separations")
c=[NAVY if s=="INF" else GREY for s in d2.acs_sector]
ax.barh(d2.industry_text, d2.quits_share_of_separations, color=c)
ax.set_xlabel("Quits as a share of all separations")
ax.set_title("In Information, most people who leave are not quitting\n(lowest voluntary share of any sector here)", loc="left")
fig.tight_layout(); fig.savefig(f"{REP}/quits_share.png", dpi=150); plt.close(fig)
print("ok")
