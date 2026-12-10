"""Figures for README / paper. Numbers come from results/*.json (copied here for transparency)."""
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


# ---- Fig 1: awake signal vs dream signal (own-item percentile minus chance) ----
groups = ["Awake: single trial,\nunseen person (text)", "Dreams: own report\n(hub-corrected, colz)"]
A = [0.546 - 0.5, 0.459 - 0.5]          # results/step2b, results/step3b_v3 nice|adabn=off|colz
B = [0.628 - 0.5, 0.469 - 0.5]          # results/step2c, results/step3b_v3 strong|adabn=off|colz
se_dream = 0.023
x = np.arange(2); w = 0.34
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
for off, vals, col, name in [(-w / 2 - 0.01, A, BLUE, "Decoder A (Step 2)"), (w / 2 + 0.01, B, ORANGE, "Decoder B (Step 2c, stronger)")]:
    ax.bar(x + off, vals, w, color=col, label=name, zorder=3)
    ax.errorbar(x[1] + off, vals[1], yerr=1.96 * se_dream, color=TXT, capsize=4, lw=1.2, zorder=4)
    for xi, v in zip(x, vals):
        if v > 0:
            ax.text(xi + off, v + 0.006, f"{v + 0.5:.3f}", ha="center", va="bottom", color=TXT, fontsize=10)
        else:
            ax.text(xi + off - 0.03, v - 0.006, f"{v + 0.5:.3f}", ha="right", va="top", color=TXT, fontsize=10)
ax.axhline(0, color=TXT, lw=1)
ax.text(1.62, 0.003, "chance (0.5)", color=TXT2, fontsize=9, ha="right", va="bottom")
ax.set_xticks(x, groups); ax.set_ylabel("percentile above chance")
ax.set_ylim(-0.11, 0.15); style(ax)
ax.set_title("A stronger awake decoder, still no signal in dreams", color=TXT, loc="left", fontsize=13)
ax.legend(frameon=False, loc="upper right", fontsize=9.5)
fig.text(0.01, 0.01, "Bars show score − 0.5; labels show the raw score. Dream error bars: 95% CI (n = 155 dreams, 27 people).",
         color=TXT2, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("figures/fig1_awake_vs_dream.png"); plt.close(fig)

# ---- Fig 2: averaging trials collapses output diversity (awake, decoder A) ----
k = [1, 2, 5, 10, 20, 80]; distinct = [165.5, 115, 87, 71, 57, 26.5]   # results/step2b
fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
ax.plot(k, distinct, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=2, zorder=3)
ax.set_xscale("log"); ax.set_xticks(k, [str(v) for v in k])
for kv, d in [(1, 165.5), (80, 26.5)]:
    ax.annotate(f"{d:g}", (kv, d), textcoords="offset points", xytext=(0, 9), ha="center", color=TXT, fontsize=10)
ax.set_xlabel("EEG trials averaged"); ax.set_ylabel("distinct top-1 answers (of 200)")
ax.set_ylim(0, 200); style(ax)
ax.set_title("Averaging EEG pulls answers toward a few 'hubs'", color=TXT, loc="left", fontsize=13)
fig.tight_layout(); fig.savefig("figures/fig2_averaging_hubs.png"); plt.close(fig)

# ---- Fig 3: collapse on dreams and its repair ----
labels = ["Plain averaging\n(Step 3 method)", "Hub removal\n(colz)"]
A3, B3 = [3, 131], [9, 130]          # results/step3b_v3 distinct top-1 concepts, n = 155 dreams
fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
x = np.arange(2)
for off, vals, col, name in [(-w / 2 - 0.01, A3, BLUE, "Decoder A"), (w / 2 + 0.01, B3, ORANGE, "Decoder B")]:
    ax.bar(x + off, vals, w, color=col, label=name, zorder=3)
    for xi, v in zip(x, vals):
        ax.text(xi + off, v + 2, str(v), ha="center", va="bottom", color=TXT, fontsize=10)
ax.set_xticks(x, labels); ax.set_ylabel("distinct top-1 concepts (155 dreams)")
ax.set_ylim(0, 160); style(ax); ax.legend(frameon=False, loc="upper left")
ax.set_title("On sleep EEG the decoder gets stuck; hub removal fixes it", color=TXT, loc="left", fontsize=12)
fig.tight_layout(); fig.savefig("figures/fig3_dream_collapse.png"); plt.close(fig)
print("ok")
