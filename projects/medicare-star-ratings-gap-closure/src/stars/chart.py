from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "reports"
d = pd.read_csv(OUT / "best_gaps_to_close.csv").head(12).iloc[::-1]
short = d.measure.str.replace("Medication Adherence for ", "Adherence: ").str.replace(r" \((RAS antagonists|Statins)\)", "", regex=True)
fig, ax = plt.subplots(figsize=(9, 5))
b = ax.barh(short, d.contracts_lifted_to_4, color=["#1b6e8c" if g == "CAHPS survey" else "#b9c4cb" for g in d.group])
ax.bar_label(b, padding=3)
ax.set_title("Contracts at 3.5 stars that would reach 4.0 by gaining one star on a measure\n(CAHPS survey measures in blue, 2027 ratings, 160 contracts)", loc="left", fontsize=11)
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.set_xticks([])
fig.tight_layout()
fig.savefig(OUT / "best_gaps.png", dpi=140)
