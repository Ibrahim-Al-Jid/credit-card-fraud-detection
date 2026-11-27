from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

COLORS = {"IsolationForest": "#9aa0a6", "PCA-reconstruction": "#f4b400",
          "LogisticRegression": "#4285f4", "LightGBM": "#db4437"}


def make_plots(y_test, scores: dict, base_rate: float, savings_curves: dict, importance, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y_test, s)
        ax.plot(r, p, label=name, color=COLORS.get(name))
    ax.axhline(base_rate, ls="--", color="black", lw=0.8, label=f"No skill ({base_rate:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall on the newest 20% of transactions")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pr_curves.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (frac, sav) in savings_curves.items():
        ax.plot(frac * 100, sav, label=name, color=COLORS.get(name))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Share of transactions flagged for review (%)")
    ax.set_ylabel("Net savings on the test period")
    ax.set_title("Money saved vs. review volume")
    ax.set_xlim(0, 2)
    ys = np.concatenate([sav[frac * 100 <= 2] for frac, sav in savings_curves.values()])
    pad = 0.05 * (ys.max() - ys.min())
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "net_savings.png", dpi=140)
    plt.close(fig)

    names, vals = importance
    order = np.argsort(vals)[-15:]
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    ax.barh(np.array(names)[order], np.array(vals)[order], color=COLORS["LightGBM"])
    ax.set_title("LightGBM: top 15 features by gain")
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=140)
    plt.close(fig)
