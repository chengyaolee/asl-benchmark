"""Test accuracy without vs. with temporal aggregation. Run from the repo root."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# test_top1 (%) for seeds 0, 1, 2 -- fill from results/*.json
runs = {
    "Linear":      {"before": [0, 0, 0], "after": [0, 0, 0]},
    "MLP":         {"before": [0, 0, 0], "after": [0, 0, 0]},
    "GRU":         {"before": [0, 0, 0], "after": [0, 0, 0]},
    "LSTM":        {"before": [0, 0, 0], "after": [0, 0, 0]},
    "Trees":       {"before": [0, 0, 0], "after": [0, 0, 0]},
    "Transformer": {"before": [0, 0, 0], "after": [0, 0, 0]},
}

names = list(runs)
x = np.arange(len(names)); w = 0.38
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for off, key, label, color in [(-w/2, "before", "No aggregation", "#9aa5b1"),
                               (+w/2, "after", "Pooling / mean readout", "#2f6fb0")]:
    m = [np.mean(runs[n][key]) for n in names]
    s = [np.std(runs[n][key]) for n in names]
    ax.bar(x + off, m, w, yerr=s, capsize=2, label=label, color=color)
ax.set_xticks(x, names, rotation=30, ha="right", fontsize=7)
ax.set_ylabel("Test top-1 (%)", fontsize=8)
ax.tick_params(axis="y", labelsize=7)
ax.legend(fontsize=6, frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = Path("results"); out.mkdir(exist_ok=True)
fig.savefig(out / "fig_pooling.pdf"); fig.savefig(out / "fig_pooling.png", dpi=200)