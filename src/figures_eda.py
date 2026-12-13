"""Render EDA figures (static PNG for PDF reports) from outputs/eda/*.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import OUT, FIG

ORIG, SYN = "#257de0", "#f47230"          # categorical slots 1 & 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "figure.dpi": 200, "savefig.bbox": "tight"})
FIG.mkdir(parents=True, exist_ok=True)
E = OUT / "eda"

# 1. Rows by source (log scale) ----------------------------------------------
s = pd.read_csv(E / "by_source.csv").sort_values("n")
fig, ax = plt.subplots(figsize=(6.2, 2.6))
col = [ORIG if x.startswith("orig") else SYN for x in s.source]
ax.barh(s.source, s.n, color=col, height=0.6)
ax.set_xscale("log"); ax.grid(axis="y", visible=False)
for y, v in enumerate(s.n):
    ax.text(v * 1.15, y, f"{v:,}", va="center", color=INK, fontsize=8)
ax.set_xlim(1e3, 2e6); ax.set_xlabel("Messages (log scale)")
ax.set_title("Messages by source")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORIG), plt.Rectangle((0, 0), 1, 1, color=SYN)],
          labels=["original (human)", "synthetic"], frameon=False, loc="lower right")
fig.savefig(FIG / "eda_by_source.png"); plt.close(fig)

# 2. Message length distribution (share of messages per word count) ---------
h = pd.read_csv(E / "length_hist.csv")
h["share"] = h.n / h.groupby("kind").n.transform("sum")
fig, ax = plt.subplots(figsize=(6.2, 2.6))
for kind, c in [("original", ORIG), ("synthetic", SYN)]:
    d = h[h.kind == kind].sort_values("n_words")
    ax.plot(d.n_words, d.share * 100, color=c, lw=2, label=kind)
ax.set_xlabel("Words per message (capped at 80)"); ax.set_ylabel("% of messages")
ax.set_title("Synthetic messages are ~3.5x longer than human ones")
ax.legend(frameon=False)
fig.savefig(FIG / "eda_length.png"); plt.close(fig)

# 3. Top filler sentences -----------------------------------------------------
f = pd.read_csv(E / "top_filler_sentences.csv").head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.2, 3.0))
ax.barh(f.s, f.n, color=SYN, height=0.6); ax.grid(axis="y", visible=False)
for y, (v, k) in enumerate(zip(f.n, f.n_intents)):
    ax.text(v + 1500, y, f"{v:,}  ({k} intents)", va="center", fontsize=7.5, color=INK2)
ax.set_xlim(0, f.n.max() * 1.35); ax.set_xlabel("Occurrences in synthetic messages")
ax.set_title("Most frequent intent-agnostic filler sentences")
fig.savefig(FIG / "eda_filler.png"); plt.close(fig)

# 4. Vocabulary -----------------------------------------------------------------
v = pd.read_csv(E / "vocab_overlap.csv").iloc[0]
lab = ["Original train", "Original test", "All synthetic\n(1.16M msgs)"]
val = [v.v_train, v.v_test, v.v_syn]
fig, ax = plt.subplots(figsize=(6.2, 2.0))
ax.barh(lab[::-1], val[::-1], color=[SYN, ORIG, ORIG], height=0.6); ax.grid(axis="y", visible=False)
for y, x in enumerate(val[::-1]):
    ax.text(x + 30, y, f"{int(x):,}", va="center", fontsize=8, color=INK)
ax.set_xlim(0, max(val) * 1.15); ax.set_xlabel("Distinct word types")
ax.set_title("Synthetic data uses a far smaller vocabulary")
fig.savefig(FIG / "eda_vocab.png"); plt.close(fig)
print("figures written to", FIG)
