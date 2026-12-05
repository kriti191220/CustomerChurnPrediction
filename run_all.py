#!/usr/bin/env python3
"""
run_all.py - rebuilds every table and figure in the churn paper from the two raw Kaggle CSVs.

Usage:
    python run_all.py                      # CSVs next to this file, results go to ./outputs
    python run_all.py --data DIR --out DIR # custom locations
    python run_all.py --quick              # fewer bootstrap resamples (smoke test only)

Pipeline (same order as the paper):
    1. combine training + testing CSV, drop the single empty row, one-hot encode
    2. 70/15/15 random split (random_state = 42)
    3. tune on the VALIDATION set only (RF, XGBoost, LR grids)
    4. fit the chosen models, score the TEST set once, bootstrap 95% CIs
    5. leakage ablation, permutation importance, calibration, segments
    6. retention-policy analysis (threshold chosen on validation, applied once to test)

Outputs (in --out):
    results_final.json, tuning_results.json, test_predictions.csv,
    tables.md (every paper table in text form), figures/fig1..fig4.png
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
RF_SEEDS = [42, 43, 44, 45, 46]          # forests larger than 100 trees average 100-tree forests
COST, VALUE, R_BASE = 500.0, 3000.0, 0.30  # INR per contact, INR per retained churner, base retention rate
LEAKY = ["Support Calls", "Payment Delay", "Last Interaction"]
INT_COLS = ["CustomerID", "Age", "Tenure", "Usage Frequency", "Support Calls",
            "Payment Delay", "Last Interaction", "Churn"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
def load_data(data_dir):
    train = pd.read_csv(data_dir / "customer_churn_dataset-training-master.csv")
    test = pd.read_csv(data_dir / "customer_churn_dataset-testing-master.csv")
    n_train_raw, n_test_raw = len(train), len(test)
    df = pd.concat([train, test], ignore_index=True)
    df = df.dropna().reset_index(drop=True)                      # removes the one empty row
    df = df.astype({c: "int64" for c in INT_COLS})
    info = {"train_file_rows": n_train_raw, "test_file_rows": n_test_raw,
            "train_rows_after_dropna": int(n_train_raw - (n_train_raw + n_test_raw - len(df))),
            "combined_rows": len(df), "columns": df.shape[1],
            "churned": int(df.Churn.sum()), "retained": int((1 - df.Churn).sum()),
            "churn_rate_pct": round(df.Churn.mean() * 100, 2)}
    return df, info


def split(df):
    y = df["Churn"]
    X = pd.get_dummies(df.drop(columns=["Churn", "CustomerID"]),
                       columns=["Gender", "Subscription Type", "Contract Length"], drop_first=True)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, random_state=SEED)
    Xte, Xva, yte, yva = train_test_split(Xtmp, ytmp, test_size=0.50, random_state=SEED)
    raw_te = df.loc[Xte.index]                                    # un-encoded test rows (for segments)
    return Xtr, Xva, Xte, ytr, yva, yte, raw_te


# ----------------------------------------------------------------------------- metrics
def counts(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return tp, tn, fp, fn


def prf(tp, tn, fp, fn):
    acc = (tp + tn) / (tp + tn + fp + fn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, f1


def point_metrics(y, s, thr=0.5):
    y = np.asarray(y); pred = (s >= thr).astype(int)
    acc, prec, rec, f1 = prf(*counts(y, pred))
    return {"accuracy": acc * 100, "precision": prec * 100, "recall": rec * 100, "f1": f1 * 100,
            "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def ece(y, p, bins=10):
    y = np.asarray(y); idx = np.minimum((p * bins).astype(int), bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return out


# ----------------------------------------------------------------------------- models
class RFAvg:
    """Average of k independent 100-tree forests (seeds 42..), i.e. the paper's 'k x 100 trees'."""
    def __init__(self, forests): self.forests = forests
    def predict_proba(self, X): return np.mean([f.predict_proba(X) for f in self.forests], axis=0)


def fit_rf_forests(Xtr, ytr, depth, seeds):
    return [RandomForestClassifier(n_estimators=100, max_depth=depth, random_state=s, n_jobs=-1).fit(Xtr, ytr)
            for s in seeds]


def make_xgb(lr=0.3, depth=6):
    return XGBClassifier(n_estimators=100, learning_rate=lr, max_depth=depth,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)


def make_lr(C=1.0, scaled=True):
    lr = LogisticRegression(C=C, max_iter=1000, random_state=SEED)
    return make_pipeline(StandardScaler(), lr) if scaled else lr


def val_row(name, setting, y, s):
    m = point_metrics(y, s)
    return {"model": name, "setting": setting, "f1": round(m["f1"], 2),
            "recall": round(m["recall"], 2), "pr_auc": round(m["pr_auc"] * 100, 2)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "outputs"))
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap resamples (smoke test)")
    a = ap.parse_args()
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    B, B_AUC = (100, 40) if a.quick else (1000, 400)
    tables = []                                                   # text version of every paper table

    # ---- 1-2. data and split
    df, info = load_data(Path(a.data))
    Xtr, Xva, Xte, ytr, yva, yte, raw_te = split(df)
    info.update({"train_n": len(Xtr), "val_n": len(Xva), "test_n": len(Xte),
                 "churn_pct_train": round(ytr.mean() * 100, 2), "churn_pct_val": round(yva.mean() * 100, 2),
                 "churn_pct_test": round(yte.mean() * 100, 2), "model_inputs": Xtr.shape[1]})
    log(f"data {info['combined_rows']} rows, churn {info['churn_rate_pct']}%, "
        f"split {info['train_n']}/{info['val_n']}/{info['test_n']}")
    yv, yt = yva.to_numpy(), yte.to_numpy()
    base_p = yt.mean()
    baseline = {"precision": base_p * 100, "recall": 100.0, "f1": 200 * base_p / (1 + base_p)}

    # ---- 3. tuning on validation only
    tune_rows, rf_val, rf_forests_by_depth = [], {}, {}
    for depth in [None, 20, 10]:
        forests = fit_rf_forests(Xtr, ytr, depth, RF_SEEDS)
        if depth is None:
            rf_forests_by_depth[depth] = forests       # keep only these in memory (RAM)
        for n_trees in [100, 300, 500]:
            k = n_trees // 100
            s = RFAvg(forests[:k]).predict_proba(Xva)[:, 1]
            rf_val[(depth, n_trees)] = s
            lab = f"{n_trees} trees, depth {depth}" + (" (default)" if (depth is None and n_trees == 100) else "")
            tune_rows.append(val_row("RF", lab, yv, s))
        del forests
    log("RF grid done")
    xgb_val, xgb_models = {}, {}
    for lr_, d in [(0.3, 6), (0.10, 6), (0.05, 6), (0.10, 4), (0.05, 4)]:
        m = make_xgb(lr_, d).fit(Xtr, ytr); xgb_models[(lr_, d)] = m
        s = m.predict_proba(Xva)[:, 1]; xgb_val[(lr_, d)] = s
        tune_rows.append(val_row("XGBoost", f"lr {lr_:.2f}, depth {d}" + (" (default)" if lr_ == 0.3 else ""), yv, s))
    log("XGB grid done")
    lr_models = {}
    m = make_lr(1.0, scaled=False).fit(Xtr, ytr)
    tune_rows.append(val_row("LR", "unscaled, C = 1 (no convergence)", yv, m.predict_proba(Xva)[:, 1]))
    for C in [1.0, 0.1, 10.0]:
        m = make_lr(C, True).fit(Xtr, ytr); lr_models[C] = m
        tune_rows.append(val_row("LR", f"standardised, C = {C:g}", yv, m.predict_proba(Xva)[:, 1]))
    # selection by validation F1 at 0.5
    best_rf = max(rf_val, key=lambda k: round(point_metrics(yv, rf_val[k])["f1"], 4))
    best_lr_C = max(lr_models, key=lambda C: round(point_metrics(yv, lr_models[C].predict_proba(Xva)[:, 1])["f1"], 4))
    best_xgb = max(xgb_val, key=lambda k: round(point_metrics(yv, xgb_val[k])["f1"], 4))
    chosen = {"rf": {"n_trees": best_rf[1], "max_depth": best_rf[0]},
              "xgb": {"learning_rate": best_xgb[0], "max_depth": best_xgb[1]}, "lr": {"C": best_lr_C}}
    log(f"chosen configs: {chosen}")
    tables.append(("TABLE III  Validation F1, recall, PR-AUC by configuration, %",
                   pd.DataFrame(tune_rows)))

    # ---- 4. final models, one pass over the test set
    rf_forests = (rf_forests_by_depth[best_rf[0]] if best_rf[0] in rf_forests_by_depth
                  else fit_rf_forests(Xtr, ytr, best_rf[0], RF_SEEDS))[: best_rf[1] // 100]
    rf = RFAvg(rf_forests)
    xgb = xgb_models[best_xgb]; lr = lr_models[best_lr_C]
    scores_val = {"RF": rf.predict_proba(Xva)[:, 1], "XGBoost": xgb.predict_proba(Xva)[:, 1],
                  "LR": lr.predict_proba(Xva)[:, 1]}
    scores = {"RF": rf.predict_proba(Xte)[:, 1], "XGBoost": xgb.predict_proba(Xte)[:, 1],
              "LR": lr.predict_proba(Xte)[:, 1]}
    names = ["RF", "XGBoost", "LR"]
    point = {n: point_metrics(yt, scores[n]) for n in names}
    val_point = {n: point_metrics(yv, scores_val[n]) for n in names}
    tn, fp, fn, tp = confusion_matrix(yt, (scores["RF"] >= 0.5).astype(int)).ravel()
    log("final models fitted and scored on test")
    rf_default = rf_forests_by_depth[None][0]          # default 100-tree forest, kept for permutation importance
    del rf, rf_forests, rf_forests_by_depth             # free RAM: unlimited-depth forests are large

    # policy threshold is chosen on VALIDATION before looking at test
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)

    def profit(y_, s_, thr, r):
        mk = s_ >= thr; n = int(mk.sum()); tp_ = int(y_[mk].sum())
        return tp_ * (r * VALUE - COST) - (n - tp_) * COST, n, tp_

    def best_thr(r):
        pr = [profit(yv, scores_val["RF"], t, r)[0] for t in grid]
        j = int(np.argmax(pr))
        return (float(grid[j]) if pr[j] > 0 else None), pr
    thr_base, _ = best_thr(R_BASE)
    log(f"validation-chosen RF threshold at r=0.3: {thr_base}")

    # ---- bootstrap (shared resamples -> paired differences)
    rng = np.random.default_rng(SEED)
    n_te = len(yt)
    preds = {n: (scores[n] >= 0.5).astype(int) for n in names}
    mask_pol = scores["RF"] >= thr_base
    boot = {n: {k: [] for k in ["accuracy", "precision", "recall", "f1"]} for n in names}
    boot_auc = {n: {"roc_auc": [], "pr_auc": []} for n in names}
    boot_pol = {"profit": [], "random": [], "adv": []}
    for b in range(B):
        idx = rng.integers(0, n_te, n_te); yb = yt[idx]
        for n in names:
            acc, prec, rec, f1 = prf(*counts(yb, preds[n][idx]))
            for k, v in zip(["accuracy", "precision", "recall", "f1"], [acc, prec, rec, f1]):
                boot[n][k].append(v * 100)
            if b < B_AUC:
                boot_auc[n]["roc_auc"].append(roc_auc_score(yb, scores[n][idx]))
                boot_auc[n]["pr_auc"].append(average_precision_score(yb, scores[n][idx]))
        mk = mask_pol[idx]; nc = int(mk.sum()); tpb = int(yb[mk].sum())
        pm = tpb * (R_BASE * VALUE - COST) - (nc - tpb) * COST
        prnd = nc * (yb.mean() * R_BASE * VALUE - COST)
        boot_pol["profit"].append(pm); boot_pol["random"].append(prnd); boot_pol["adv"].append(pm - prnd)
    ci = lambda v, d=2: [round(float(np.percentile(v, 2.5)), d), round(float(np.percentile(v, 97.5)), d)]
    ci_res = {n: {k: ci(boot[n][k]) for k in boot[n]} | {k: ci(boot_auc[n][k], 3) for k in boot_auc[n]}
              for n in names}
    diff = {}
    for a_, b_ in [("RF", "LR"), ("XGBoost", "LR"), ("RF", "XGBoost")]:
        d = {"f1": np.array(boot[a_]["f1"]) - np.array(boot[b_]["f1"]),
             "recall": np.array(boot[a_]["recall"]) - np.array(boot[b_]["recall"]),
             "roc_auc": np.array(boot_auc[a_]["roc_auc"]) - np.array(boot_auc[b_]["roc_auc"]),
             "pr_auc": np.array(boot_auc[a_]["pr_auc"]) - np.array(boot_auc[b_]["pr_auc"])}
        diff[f"{a_}-{b_}"] = {k: {"point": round(float(point[a_][k] - point[b_][k]), 4),
                                  "ci95": ci(v, 4)} for k, v in d.items()}
    log("bootstrap done")

    rows = []
    for key, lab, d in [("accuracy", "Accuracy", 2), ("precision", "Precision", 2), ("recall", "Recall", 2),
                        ("f1", "F1-score", 2), ("roc_auc", "ROC-AUC", 3), ("pr_auc", "PR-AUC", 3)]:
        rows.append([lab] + [f"{point[n][key]:.{d}f} ({ci_res[n][key][0]:.{d}f}-{ci_res[n][key][1]:.{d}f})"
                             for n in names])
    tables.append(("TABLE II  Test-set performance, % (95% bootstrap CI)",
                   pd.DataFrame(rows, columns=["Metric", "Random Forest", "XGBoost", "Logistic Reg."])))

    # ---- 5a. leakage ablation (retrain without the three medium-risk features)
    keep = [c for c in Xtr.columns if c not in LEAKY]
    ab = {"RF": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
                .fit(Xtr[keep], ytr).predict_proba(Xte[keep])[:, 1],
          "XGBoost": make_xgb(*best_xgb).fit(Xtr[keep], ytr).predict_proba(Xte[keep])[:, 1],
          "LR": make_lr(best_lr_C, True).fit(Xtr[keep], ytr).predict_proba(Xte[keep])[:, 1]}
    ablation = {n: {"f1_full": round(point[n]["f1"], 2), "f1_without": round(point_metrics(yt, ab[n])["f1"], 2),
                    "roc_auc_without": round(point_metrics(yt, ab[n])["roc_auc"], 3)} for n in names}
    log("ablation done")

    # ---- 5b. permutation importance (default RF, 20,000 validation rows, 3 repeats, ROC-AUC drop)
    from sklearn.inspection import permutation_importance
    sub = Xva.sample(20000, random_state=SEED); ys = yva.loc[sub.index]
    pi_ = permutation_importance(rf_default, sub, ys, scoring="roc_auc", n_repeats=3, random_state=SEED, n_jobs=1)
    perm = {c: float(v) for c, v in zip(sub.columns, pi_.importances_mean)}
    perm = dict(sorted(perm.items(), key=lambda kv: -kv[1]))
    log("permutation importance done")

    # ---- 5c. calibration (maps fitted on validation scores, evaluated on test)
    calib, cal_scores = {}, {}
    for n in names:
        iso = IsotonicRegression(out_of_bounds="clip").fit(scores_val[n], yv)
        platt = LogisticRegression().fit(logit(scores_val[n]), yv)
        p_iso = iso.predict(scores[n]); p_pl = platt.predict_proba(logit(scores[n]))[:, 1]
        cal_scores[n] = p_iso
        calib[n] = {"brier_raw": round(brier_score_loss(yt, scores[n]), 4),
                    "brier_isotonic": round(brier_score_loss(yt, p_iso), 4),
                    "ece_raw": round(ece(yt, scores[n]), 4), "ece_platt": round(ece(yt, p_pl), 4),
                    "ece_isotonic": round(ece(yt, p_iso), 4)}
    tables.append(("TABLE IV  Test-set calibration (fitted on validation set)",
                   pd.DataFrame([[n] + list(calib[n].values()) for n in names],
                                columns=["Model", "Brier raw", "Brier iso", "ECE raw", "ECE Platt", "ECE iso"])))

    # ---- 5d. segments (RF at 0.5)
    seg = raw_te.copy(); seg["pred"] = (scores["RF"] >= 0.5).astype(int); seg["y"] = yt
    seg["Tenure (months)"] = pd.cut(seg["Tenure"], [0, 20, 40, 60], labels=["1-20", "21-40", "41-60"])
    seg["Total spend tier"] = pd.qcut(seg["Total Spend"], 3, labels=["Low", "Mid", "High"])
    seg["Age band"] = pd.cut(seg["Age"], [17, 30, 45, 65], labels=["18-30", "31-45", "46-65"])
    seg["Contract"] = pd.Categorical(seg["Contract Length"], ["Monthly", "Quarterly", "Annual"])
    seg["Gender_"] = pd.Categorical(seg["Gender"], ["Female", "Male"])
    seg_rows = []
    for g, col in [("Tenure (months)", "Tenure (months)"), ("Total spend tier", "Total spend tier"),
                   ("Contract", "Contract"), ("Gender", "Gender_"), ("Age band", "Age band")]:
        for lev, d in seg.groupby(col, observed=True):
            tp_, tn_, fp_, fn_ = counts(d["y"].to_numpy(), d["pred"].to_numpy())
            _, prec, rec, _ = prf(tp_, tn_, fp_, fn_)
            seg_rows.append([g, str(lev), len(d), round(d["y"].mean() * 100, 1), round(prec * 100, 1),
                             round(rec * 100, 1), round(d["pred"].mean() * 100, 1)])
    seg_df = pd.DataFrame(seg_rows, columns=["Group", "Segment", "n", "Churn %", "Prec. %", "Recall %", "Flagged %"])
    tables.append(("TABLE V  Random Forest by segment (test set, threshold 0.5)", seg_df))

    # ---- 6. retention policy
    pi = base_p
    r_star = {"rf_operating_point": None, "random": COST / (VALUE * pi), "perfect": COST / VALUE}
    sweep = []
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pf, n, tp_ = profit(yv, scores_val["RF"], t, R_BASE)
        sweep.append([t, round(n / len(yv) * 100, 1), round(tp_ / n * 100, 1), round(tp_ / yv.sum() * 100, 1),
                      round(pf / 1e6, 2)])
    tables.append(("TABLE VI  Validation threshold sweep for RF at r = 0.3",
                   pd.DataFrame(sweep, columns=["Threshold", "Contacted %", "Precision %", "Recall %", "Profit, INR M"])))
    pf, n_c, tp_c = profit(yt, scores["RF"], thr_base, R_BASE)
    r_star["rf_operating_point"] = COST / (VALUE * tp_c / n_c)
    rnd = n_c * (pi * R_BASE * VALUE - COST)
    policy = {"threshold": thr_base, "contacted": n_c, "contacted_pct": round(n_c / n_te * 100, 1),
              "precision_pct": round(tp_c / n_c * 100, 1), "recall_pct": round(tp_c / yt.sum() * 100, 1),
              "profit_inr_m": round(pf / 1e6, 2), "profit_ci95_inr_m": ci(np.array(boot_pol["profit"]) / 1e6),
              "profit_per_customer_inr": round(pf / n_te, 0),
              "random_same_budget_inr_m": round(rnd / 1e6, 2),
              "advantage_inr_m": round((pf - rnd) / 1e6, 2),
              "advantage_ci95_inr_m": ci(np.array(boot_pol["adv"]) / 1e6),
              "break_even_r_pct": {k: round(v * 100, 1) for k, v in r_star.items()}}
    order = np.argsort(-scores["RF"], kind="stable")
    topk = []
    for k in range(10, 70, 10):
        n = int(round(k / 100 * n_te)); sel = order[:n]; tp_ = int(yt[sel].sum())
        m_ = tp_ * (R_BASE * VALUE - COST) - (n - tp_) * COST
        r_ = n * (pi * R_BASE * VALUE - COST)
        topk.append([k, n, round(tp_ / n * 100, 1), round(tp_ / yt.sum() * 100, 1),
                     round(m_ / 1e6, 2), round(r_ / 1e6, 3), round((m_ - r_) / 1e6, 2)])
    tables.append(("TABLE VII  Equal-budget comparison, top-k% by RF score (test, r = 0.3)",
                   pd.DataFrame(topk, columns=["k%", "Contacts", "Prec. %", "Recall %", "Model INR M",
                                               "Random INR M", "Gain INR M"])))
    sens = []
    for r in [0.1, 0.2, 0.3, 0.5, 1.0]:
        t, _ = best_thr(r)
        if t is None:
            sens.append([r, "none", 0.0, 0.0, 0.0, 0.0]); continue
        pf_, n_, _ = profit(yt, scores["RF"], t, r)
        rn_ = n_ * (pi * r * VALUE - COST)
        sens.append([r, t, round(n_ / n_te * 100, 1), round(pf_ / 1e6, 2), round(rn_ / 1e6, 2),
                     round((pf_ - rn_) / 1e6, 2)])
    tables.append(("TABLE VIII  Test-set profit by retention-success rate r (INR million)",
                   pd.DataFrame(sens, columns=["r", "Threshold", "Contacted %", "RF profit", "Random same budget",
                                               "Difference"])))
    log("policy done")

    # ---- figures
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
    cm = confusion_matrix(yt, (scores["RF"] >= 0.5).astype(int))
    ax[0].imshow(cm, cmap="Blues"); ax[0].set_title("(a) RF, test set")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[0].set_xticks([0, 1], ["Stay", "Churn"]); ax[0].set_yticks([0, 1], ["Stay", "Churn"])
    ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("Actual")
    for n, lab in zip(names, ["RF", "XGBoost", "Logistic Reg."]):
        fpr, tpr, _ = roc_curve(yt, scores[n]); ax[1].plot(fpr, tpr, label=f"{lab} ({point[n]['roc_auc']:.3f})")
    ax[1].plot([0, 1], [0, 1], "k:", lw=0.7); ax[1].set_title("(b) ROC curves, test set")
    ax[1].set_xlabel("False-positive rate"); ax[1].set_ylabel("True-positive rate"); ax[1].legend(title="AUC")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig1_confusion_roc.png", dpi=300); plt.close(fig)

    top = list(perm.items())[:15][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh([k for k, _ in top], [v for _, v in top], color="#1f4e79")
    ax.set_xlabel("Mean drop in ROC-AUC when feature is permuted (validation)")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig2_permutation_importance.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot([0, 1], [0, 1], "k:", lw=0.8, label="Perfect")
    for lab, p, mk in [("RF raw", scores["RF"], "o-"), ("RF isotonic", cal_scores["RF"], "s--"),
                       ("LR raw", scores["LR"], "^-")]:
        bins = np.minimum((p * 10).astype(int), 9); xs, ys_ = [], []
        for b in range(10):
            m_ = bins == b
            if m_.sum() >= 50:
                xs.append(p[m_].mean()); ys_.append(yt[m_].mean())
        ax.plot(xs, ys_, mk, ms=3, label=lab)
    ax.set_xlabel("Mean predicted churn probability"); ax.set_ylabel("Observed churn rate"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "figures" / "fig3_reliability.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ks = np.arange(1, 101)
    for r, ls in [(0.3, "-"), (0.5, "--")]:
        mdl, rd = [], []
        for k in ks:
            n = int(round(k / 100 * n_te)); tp_ = int(yt[order[:n]].sum())
            mdl.append((tp_ * (r * VALUE - COST) - (n - tp_) * COST) / 1e6)
            rd.append(n * (pi * r * VALUE - COST) / 1e6)
        ax.plot(ks, mdl, ls, label=f"RF-ranked, r = {r}"); ax.plot(ks, rd, ls, color="grey", label=f"Random, r = {r}")
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("Customers contacted (% of test set)")
    ax.set_ylabel("Net profit (INR million)"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "figures" / "fig4_profit_vs_budget.png", dpi=300); plt.close(fig)

    # ---- write outputs
    results = {"data": info, "trivial_all_churn_baseline": baseline, "chosen_configs": chosen,
               "test_metrics": {n: {k: round(float(v), 4) for k, v in point[n].items()} for n in names},
               "test_ci95": ci_res, "paired_differences": diff,
               "validation_metrics": {n: {k: round(float(v), 4) for k, v in val_point[n].items()} for n in names},
               "rf_confusion_test": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
                                     "flagged_pct": round((fp + tp) / n_te * 100, 1)},
               "leakage_ablation": ablation, "permutation_importance": {k: round(v, 4) for k, v in perm.items()},
               "calibration": calib, "segments": seg_df.to_dict("records"), "policy": policy,
               "bootstrap": {"resamples": B, "resamples_auc": B_AUC, "seed": SEED}}
    (out / "results_final.json").write_text(json.dumps(results, indent=2, default=float))
    (out / "tuning_results.json").write_text(json.dumps(tune_rows, indent=2))
    pd.DataFrame({"y_true": yt, "rf_score": scores["RF"], "xgb_score": scores["XGBoost"],
                  "lr_score": scores["LR"], "rf_score_isotonic": cal_scores["RF"]},
                 index=Xte.index).to_csv(out / "test_predictions.csv", index_label="row_id")
    with open(out / "tables.md", "w") as f:
        for title, t in tables:
            f.write(f"### {title}\n\n{t.to_markdown(index=False)}\n\n")
    log(f"done. outputs in {out}")


if __name__ == "__main__":
    main()
