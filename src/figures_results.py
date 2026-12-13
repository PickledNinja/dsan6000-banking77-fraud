"""Render results figures (static PNG) from outputs/model/*.csv and outputs/gold/*.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import OUT, FIG

ORIG, SYN, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "figure.dpi": 200, "savefig.bbox": "tight"})
FIG.mkdir(parents=True, exist_ok=True)
M = OUT / "model"

# 1. Experiments: accuracy on human test set ---------------------------------
r = pd.read_csv(M / "results.csv")
t = r[r.experiment.str.endswith("orig_test")].copy()
names = {"A_orig_only": "A  original only", "B_syn_only": "B  synthetic only",
         "C_combined": "C  original + synthetic", "D_syn_core": "D  synthetic, filler removed",
         "E_combined_core": "E  orig + syn, filler removed",
         "F_combined_LR_sample": "F  orig + 60k syn (log. reg.)",
         "G_orig_only_LR": "G  original only (log. reg.)"}
t["name"] = t.experiment.str.split("__").str[0].map(names)
t = t.iloc[::-1]
color = [ORIG if n[0] in "AG" else SYN if n[0] in "BD" else AQUA for n in t.name]
fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.barh(t.name, t.accuracy * 100, color=color, height=0.6); ax.grid(axis="y", visible=False)
for y, (a, h) in enumerate(zip(t.accuracy, t.high_risk_recall)):
    ax.text(a * 100 + 1, y, f"{a:.1%}   (high-risk recall {h:.0%})", va="center", fontsize=7.5, color=INK2)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORIG, SYN, AQUA)],
          labels=["original only", "synthetic only", "original + synthetic"], frameon=False,
          loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=3, fontsize=7.5)
ax.set_xlim(0, 125); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("Accuracy on human-written test set (%)")
ax.set_title("The best model uses only the 10k real messages")
fig.savefig(FIG / "res_experiments.png"); plt.close(fig)

# 2. Synthetic holdout vs human test (same model) -------------------------------
b = r[r.experiment.str.startswith("B_syn_only")].set_index("experiment").accuracy
fig, ax = plt.subplots(figsize=(6.2, 1.5))
lab = ["Held-out synthetic", "Human-written test"]
val = [b["B_syn_only__syn_holdout"] * 100, b["B_syn_only__orig_test"] * 100]
ax.barh(lab[::-1], val[::-1], color=[SYN, SYN], height=0.55); ax.grid(axis="y", visible=False)
for y, v in enumerate(val[::-1]):
    ax.text(v + 1, y, f"{v:.1f}%", va="center", fontsize=8, color=INK)
ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("Accuracy (%)")
ax.set_title("Same synthetic-trained model, two test sets")
fig.savefig(FIG / "res_holdout_gap.png"); plt.close(fig)

# 3. Dose-response ------------------------------------------------------------
try:
    d = pd.read_csv(M / "synthetic_dose.csv")
    mix = d[d.setting == "mix"].sort_values("ratio")
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    x = mix.ratio.replace(0, 0.1)
    ax.plot(x, mix.accuracy * 100, color=SYN, lw=2, marker="o", ms=4)
    ax.axhline(mix.accuracy.iloc[0] * 100, color=ORIG, lw=1, ls="--")
    ax.text(x.iloc[-1], mix.accuracy.iloc[0] * 100 - 0.6, "original-only baseline", color=INK2, fontsize=8, ha="right")
    ax.set_xscale("log")
    ax.set_xticks(x); ax.set_xticklabels(["0"] + [f"{v:g}" for v in mix.ratio.iloc[1:]])
    ax.set_xlabel("Synthetic rows added per original training row (log scale)")
    ax.set_ylabel("Accuracy on human test (%)")
    ax.set_title("Each extra synthetic row dilutes the real signal")
    fig.savefig(FIG / "res_dose.png"); plt.close(fig)
except FileNotFoundError:
    print("no dose results yet")
print("figures written")

# 4. Hourly fraud monitor (simulated arrival times, planted incident) -----------
try:
    mon = pd.read_csv(OUT / "gold" / "q6_hourly_monitor.csv", parse_dates=["ts_hour"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.2, 3.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.3], "hspace": 0.35})
    a1.plot(mon.ts_hour, mon.n_total, color=INK2, lw=0.8)
    a1.set_ylabel("Messages / hour")
    a1.set_title("Uneven simulated traffic: daily peaks, quieter weekends")
    a2.plot(mon.ts_hour, mon.share_high * 100, color=ORIG, lw=0.9, label="high-risk share this hour")
    a2.plot(mon.ts_hour, mon.baseline_share * 100, color=INK, lw=1, ls="--", label="trailing 7-day baseline")
    al = mon[mon.alert.astype(str) == "True"]
    a2.scatter(al.ts_hour, al.share_high * 100, s=28, color=SYN, zorder=3, label=f"alert (z ≥ 4): {len(al)} hours")
    a2.annotate("planted incident\nThu 19 Nov 14:00–17:00", (al.ts_hour.iloc[0], al.share_high.max() * 100),
                xytext=(-95, -4), textcoords="offset points", fontsize=7.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    a2.set_ylabel("High-risk share (%)")
    a2.set_title("Hourly monitor flags only the planted fraud spike")
    a2.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    import matplotlib.dates as mdates
    a2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    fig.savefig(FIG / "res_monitor.png"); plt.close(fig)
except FileNotFoundError:
    print("no monitor results yet")
