"""
plot_stress_index.py -- draws the stress-index figure of the paper.

Inputs:
  --prices   the Yahoo Finance ^GSPC daily CSV (see data/README.md)
  --index    the stress-index CSV written by giorno_qr_estimates.py,
             or results/sp500_stress_index_1928_2026.csv
Run:  python plot_stress_index.py --prices GSPC_daily_1928.csv --index ../results/sp500_stress_index_1928_2026.csv
Requires: numpy, pandas, matplotlib.
"""
import argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.dates as mdates

ap = argparse.ArgumentParser()
ap.add_argument("--prices", required=True)
ap.add_argument("--index", required=True)
ap.add_argument("--out", default="stress_index_1928_2026.png")
args = ap.parse_args()

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
df = pd.read_csv(args.index, parse_dates=["Date"])
g = pd.read_csv(args.prices, skiprows=[1, 2]).rename(columns={"Price": "Date"})
g["Date"] = pd.to_datetime(g["Date"]); g = g.dropna(subset=["Close"])
s = df.stress_belief_full_hindsight.values > 0.5; d = df.Date.values
worst = df.nsmallest(15, "log_return_pct")
print("share of days in stress %.1f%%; worst 15 days with prior-day belief > 0.5: %d"
      % (100 * s.mean(), int((worst.stress_belief_realtime_prior_day > 0.5).sum())))

fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.12))
edges = np.diff(np.r_[0, s.astype(int), 0]); st = np.where(edges == 1)[0]; en = np.where(edges == -1)[0] - 1
for ax in (a1, a2):
    for i0, i1 in zip(st, en):
        ax.axvspan(d[i0], d[i1], color="#E8C9C9", lw=0, zorder=0)
a1.plot(g["Date"], g["Close"], color="black", lw=0.6)
a1.set_yscale("log"); a1.set_yticks([10, 100, 1000, 10000]); a1.set_yticklabels(["10", "100", "1k", "10k"])
a1.set_ylabel("S&P 500 (log scale)")
a1.set_title("Crashes come inside the stress regime: 14 of the 15 worst days, 1928–2026", loc="left")
a1.text(pd.Timestamp("1948-01-01"), 2000, "shaded: stress regime (27% of days)\ndots in b: the 15 worst days, at the\n"
        "belief held the day before", fontsize=8, color="#6B6B6B", va="center")
a2.plot(df.Date, df.stress_belief_realtime_end_of_day, color="#7A1F1F", lw=0.3)
a2.scatter(worst.Date, worst.stress_belief_realtime_prior_day, s=14, color="black", zorder=3)
for dte, lab in (("1929-10-28", "1929"), ("1987-10-19", "1987"), ("2008-10-15", "2008"), ("2020-03-16", "2020")):
    row = df[df.Date == pd.Timestamp(dte)].iloc[0]
    a2.text(row.Date, 1.12, lab, fontsize=7, ha="center", va="bottom")
row = df[df.Date == pd.Timestamp("1946-09-03")].iloc[0]
a2.annotate("1946", (row.Date, row.stress_belief_realtime_prior_day), xytext=(row.Date + pd.Timedelta(days=900), 0.62),
            fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5, color="black"))
a2.set_ylabel("Real-time stress\nprobability"); a2.set_ylim(-0.04, 1.25); a2.set_yticks([0, 0.5, 1])
a2.xaxis.set_major_locator(mdates.YearLocator(10)); a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a2.margins(x=0.005)
for ax, lab in ((a1, "a"), (a2, "b")):
    ax.text(-0.09, 1.02, lab, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.savefig(args.out)
print("saved", args.out)
