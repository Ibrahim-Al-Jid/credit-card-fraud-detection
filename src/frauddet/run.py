"""Experiment: chronological split, tune on validation, evaluate once on the newest data.

    python -m frauddet.run
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from . import data
from .metrics import best_cost_threshold, bootstrap_ci, net_savings, paired_bootstrap_diff, summarize
from .models import IsolationForestDetector, LightGBMDetector, LogisticDetector, PCAReconstruction

ROOT = Path(__file__).resolve().parents[2]
REVIEW_COST = 5.0  # assumption: one analyst review costs 5 currency units


def main(out: Path = ROOT / "results") -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    df = data.load(data.download())
    sp = data.chronological_split(df)
    Xtr, Xva, Xte = (data.make_features(s) for s in (sp.train, sp.val, sp.test))
    ytr, yva, yte = (s["Class"].to_numpy() for s in (sp.train, sp.val, sp.test))
    stats = {
        "transactions_after_dedup": int(len(df)), "frauds": int(df["Class"].sum()),
        "fraud_rate": float(df["Class"].mean()),
        "train": [int(len(ytr)), int(ytr.sum())], "val": [int(len(yva)), int(yva.sum())],
        "test": [int(len(yte)), int(yte.sum())],
    }
    print(stats)

    # ---- tuning on validation (average precision) ----
    tuning = []
    best_lgb = None
    for nl, lr, spw in itertools.product((7, 15, 31), (0.03, 0.1), (1.0, 10.0)):
        m = LightGBMDetector(num_leaves=nl, learning_rate=lr, scale_pos_weight=spw).fit(Xtr, ytr)
        ap = average_precision_score(yva, m.score(Xva))
        tuning.append({"model": "LightGBM", "num_leaves": nl, "learning_rate": lr,
                       "scale_pos_weight": spw, "val_pr_auc": ap})
        if best_lgb is None or ap > best_lgb[0]:
            best_lgb = (ap, dict(num_leaves=nl, learning_rate=lr, scale_pos_weight=spw))
    best_C = None
    for C in (0.001, 0.01, 0.1, 1.0):
        ap = average_precision_score(yva, LogisticDetector(C).fit(Xtr, ytr).score(Xva))
        tuning.append({"model": "LogisticRegression", "C": C, "val_pr_auc": ap})
        if best_C is None or ap > best_C[0]:
            best_C = (ap, C)
    best_k = None
    for k in (3, 5, 10, 20):
        ap = average_precision_score(yva, PCAReconstruction(k).fit(Xtr, ytr).score(Xva))
        tuning.append({"model": "PCA-reconstruction", "n_components": k, "val_pr_auc": ap})
        if best_k is None or ap > best_k[0]:
            best_k = (ap, k)
    pd.DataFrame(tuning).to_csv(out / "tuning_validation.csv", index=False)
    best = {"LightGBM": best_lgb[1], "LogisticRegression": {"C": best_C[1]},
            "PCA-reconstruction": {"n_components": best_k[1]}}
    print(best)

    # ---- final fit on train + validation, a single evaluation on test ----
    Xfull, yfull = pd.concat([Xtr, Xva]), np.concatenate([ytr, yva])
    amount_te = sp.test["Amount"].to_numpy()
    amount_va = sp.val["Amount"].to_numpy()

    # review-budget threshold is chosen on validation using models fitted on train only
    def make(name):
        return {"IsolationForest": lambda: IsolationForestDetector(),
                "PCA-reconstruction": lambda: PCAReconstruction(best_k[1]),
                "LogisticRegression": lambda: LogisticDetector(best_C[1]),
                "LightGBM": lambda: LightGBMDetector(**best_lgb[1])}[name]()

    results, scores, thresholds, savings_curves = {}, {}, {}, {}
    for name in ("IsolationForest", "PCA-reconstruction", "LogisticRegression", "LightGBM"):
        va_model = make(name).fit(Xtr, ytr)
        thr, _ = best_cost_threshold(yva, amount_va, va_model.score(Xva), REVIEW_COST)
        final = make(name).fit(Xfull, yfull)
        s = final.score(Xte)
        scores[name] = s
        res = summarize(yte, s)
        res["pr_auc_ci95"] = list(bootstrap_ci(yte, s, average_precision_score))
        flagged = s >= thr if np.isfinite(thr) else np.zeros(len(s), bool)
        res["cost_threshold_from_validation"] = None if not np.isfinite(thr) else float(thr)
        res["flagged"] = int(flagged.sum())
        res["frauds_caught"] = int((flagged & (yte == 1)).sum())
        res["net_savings"] = net_savings(yte, amount_te, flagged, REVIEW_COST)
        results[name] = res
        order = np.argsort(-s, kind="stable")
        gain = np.where(yte[order] == 1, amount_te[order], 0.0) - REVIEW_COST
        savings_curves[name] = (np.arange(1, len(s) + 1) / len(s), np.cumsum(gain))
        if name == "LightGBM":
            lgb_final = final
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})

    d, lo, hi = paired_bootstrap_diff(yte, scores["LightGBM"], scores["LogisticRegression"], average_precision_score)
    lgb_vs_lr = {"pr_auc_diff": d, "ci95": [lo, hi]}
    print("LightGBM - Logistic PR-AUC:", lgb_vs_lr)

    total_fraud_amount = float(amount_te[yte == 1].sum())
    oracle = total_fraud_amount - REVIEW_COST * int(yte.sum())

    # ---- why the split matters: same model, random split ----
    Xall, yall = data.make_features(df), df["Class"].to_numpy()
    Xa, Xb, ya, yb = train_test_split(Xall, yall, test_size=0.2, stratify=yall, random_state=0)
    rand_ap = average_precision_score(
        yb, LightGBMDetector(**best_lgb[1]).fit(Xa, ya).score(Xb))
    n80 = int(len(df) * 0.8)
    time_ap = average_precision_score(
        yall[n80:], LightGBMDetector(**best_lgb[1]).fit(Xall.iloc[:n80], yall[:n80]).score(Xall.iloc[n80:]))

    importance = (list(Xfull.columns), lgb_final.model.booster_.feature_importance("gain").tolist())

    payload = {
        "dataset": stats, "review_cost_assumption": REVIEW_COST, "best_params": best,
        "test": results,
        "lightgbm_minus_logistic_pr_auc": lgb_vs_lr,
        "test_fraud_amount_total": total_fraud_amount,
        "test_oracle_net_savings": oracle,
        "split_comparison_lightgbm_pr_auc": {"random_80_20_split": float(rand_ap),
                                              "chronological_80_20_split": float(time_ap)},
        "seconds": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))
    from .plots import make_plots
    make_plots(yte, scores, float(yte.mean()), savings_curves, importance, out.parent / "assets")
    print("random vs chrono:", rand_ap, time_ap, "oracle", oracle, f"{time.time()-t0:.0f}s")
    return payload


if __name__ == "__main__":
    main()
