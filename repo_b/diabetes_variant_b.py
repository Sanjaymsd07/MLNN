#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pima-style diabetes data: Random Forest vs XGBoost  — Variant B
---------------------------------------------------------------

Pipeline at a glance
    raw xlsx ──► text repair ──► physiological range checks ──► dedupe
             ──► EDA figures (eda_*.png)
             ──► split-fraction study (90/10, 75/25, 70/30 × 10 repeats)
             ──► tuning   RF : GridSearchCV          (scored on ROC-AUC)
                          XGB: RandomizedSearchCV    (scored on ROC-AUC)
             ──► decision threshold chosen by cross-validation to maximise F2
             ──► evaluation figures (eval_*.png) + CSV tables

Design choices that differ from a "default" approach
    * Random Forest gets KNN imputation (k = 5, on standardised data) so a
      missing insulin value is estimated from similar patients, not a median.
    * XGBoost gets NO imputation: its trees learn a default branch for NaN.
    * Models are tuned on ROC-AUC (ranking quality); the operating threshold
      is then set separately to favour recall (F2 weights recall 2x precision).

Usage
    pip install -r requirements.txt
    python diabetes_variant_b.py [optional/path/to/data.xlsx]

Outputs go to ./output_b/figures and ./output_b/tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, accuracy_score, average_precision_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_predict,
                                     learning_curve, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ════════════════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════════════════
RANDOM_STATE = 7
ROOT = Path(__file__).resolve().parent
XLSX = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "MLNN_assignment_data_2026A.xlsx"
OUT = ROOT / "output_b"
FIGS, TABS = OUT / "figures", OUT / "tables"
for d in (FIGS, TABS):
    d.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10})
PALETTE = ["#2A9D8F", "#E76F51"]   # healthy, diabetic

RENAME = {0: "preg", 1: "glucose", 2: "bp", 3: "skin", 4: "insulin",
          5: "bmi", 6: "dpf", 7: "age", 8: "diabetic"}
PRETTY = {"preg": "Pregnancies", "glucose": "Glucose (mg/dL)",
          "bp": "Diastolic BP (mmHg)", "skin": "Skin fold (mm)",
          "insulin": "Insulin (µU/ml)", "bmi": "BMI (kg/m²)",
          "dpf": "Pedigree function", "age": "Age (years)"}
INPUTS = list(PRETTY)

# Plausible physiological ranges; anything outside is treated as not recorded.
# (0 is outside the range for glucose, bp, skin, insulin and bmi.)
VALID_RANGE = {"preg": (0, 20), "glucose": (40, 400), "bp": (20, 150),
               "skin": (5, 100), "insulin": (10, 1000), "bmi": (12, 80),
               "dpf": (0, 3), "age": (18, 100)}

# ════════════════════════════════════════════════════════════════════════════
# Step 1 — read & repair
# ════════════════════════════════════════════════════════════════════════════
NUMBER_PATTERN = r"(-?\d+(?:[.,]\d+)?)"   # first number in the cell, '.' or ',' decimal


def to_numeric_column(col: pd.Series) -> pd.Series:
    """Vectorised repair of one column.

    Steps: lower-case text → map the word 'zero' → pull out the first number
    with a regex (this drops quotes and unit suffixes in one go) → swap a
    decimal comma for a point → float. Cells with no number ('?', 'missing',
    blanks) come out as NaN.
    """
    txt = col.astype("string").str.strip().str.lower()
    txt = txt.replace({"zero": "0"})
    num = txt.str.extract(NUMBER_PATTERN, expand=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(num, errors="coerce")


def to_label(col: pd.Series) -> pd.Series:
    """Collapse every spelling of the outcome into 1 (diabetic) / 0 (healthy)."""
    txt = col.astype("string").str.strip().str.lower()
    positive = txt.isin(["1", "yes", "true", "pos", "positive"])
    negative = txt.isin(["0", "no", "false", "neg", "negative"])
    return pd.Series(np.select([positive, negative], [1, 0], default=-1), index=col.index)


raw = pd.read_excel(XLSX, header=None, skiprows=2)      # rows 0-1 = blank + header
raw = raw.rename(columns=RENAME)
audit = []                                               # one row per repair type

data = raw.copy()
for c in INPUTS:
    before_na = raw[c].isna().sum()
    is_plain = pd.to_numeric(raw[c], errors="coerce").notna()
    data[c] = to_numeric_column(raw[c])
    audit.append({"column": c,
                  "blank_cells": int(before_na),
                  "text_cells_recovered": int((~is_plain & data[c].notna() & raw[c].notna()).sum()),
                  "placeholders_to_NaN": int((raw[c].notna() & data[c].isna()).sum())})
data["diabetic"] = to_label(raw["diabetic"])
assert (data["diabetic"] >= 0).all(), "unknown label spelling found"

# Range check: impossible zeros, -999 codes, ages of 500 etc. become NaN
for c, (lo, hi) in VALID_RANGE.items():
    bad = data[c].notna() & ~data[c].between(lo, hi)
    next(a for a in audit if a["column"] == c)["out_of_range_to_NaN"] = int(bad.sum())
    data.loc[bad, c] = np.nan

n_dupes = int(data.duplicated().sum())
data = data.drop_duplicates(ignore_index=True)

audit_df = pd.DataFrame(audit).set_index("column")
audit_df["missing_after_cleaning"] = data[INPUTS].isna().sum()
audit_df.to_csv(TABS / "cleaning_audit.csv")
data.to_csv(TABS / "clean_data.csv", index=False)
print(f"[clean] rows {len(raw)} → {len(data)}  (duplicates dropped: {n_dupes})")
print(audit_df.to_string())

X, y = data[INPUTS], data["diabetic"].astype(int)
print(f"[clean] diabetic share = {y.mean():.3f}")

# ════════════════════════════════════════════════════════════════════════════
# Step 2 — exploratory figures
# ════════════════════════════════════════════════════════════════════════════
# (a) Missingness map: each row a patient, sorted by outcome
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 4.3),
                               gridspec_kw={"width_ratios": [1, 2.2], "wspace": 0.45})
share = y.value_counts().sort_index()
ax0.pie(share, colors=PALETTE, autopct="%1.1f%%", startangle=90,
        wedgeprops={"edgecolor": "white"}, textprops={"color": "white", "weight": "bold"})
ax0.legend([f"Healthy (n={share[0]})", f"Diabetic (n={share[1]})"],
           loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=1, frameon=False)
ax0.set_title("Outcome classes")
order = data.sort_values("diabetic").index
sns.heatmap(data.loc[order, INPUTS].isna().T, cbar=False, cmap=["#F1F1F1", "#264653"],
            ax=ax1, xticklabels=False, yticklabels=[PRETTY[c] for c in INPUTS])
ax1.axvline((y == 0).sum(), color=PALETTE[1], lw=2)
ax1.set_title("Missing-value map (dark = missing); patients sorted healthy → diabetic")
ax1.set_xlabel("Patients")
fig.savefig(FIGS / "eda_1_classes_missing_map.png"); plt.close(fig)

# (b) Violin plots by class
fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
for ax, c in zip(axes.flat, INPUTS):
    sns.violinplot(data=data, x="diabetic", y=c, hue="diabetic", palette=PALETTE,
                   ax=ax, legend=False, inner="quartile", cut=0)
    ax.set_xticks([0, 1], ["Healthy", "Diabetic"]); ax.set_xlabel("")
    ax.set_ylabel(""); ax.set_title(PRETTY[c])
fig.suptitle("Feature distributions by outcome (violin with quartiles)", fontsize=13)
fig.tight_layout(); fig.savefig(FIGS / "eda_2_violins.png"); plt.close(fig)

# (c) Spearman correlation (rank based: robust to the skew in insulin / dpf)
rho = data.corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.5, 6.3))
sns.heatmap(rho, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1,
            xticklabels=[PRETTY.get(c, "Diabetic") for c in rho],
            yticklabels=[PRETTY.get(c, "Diabetic") for c in rho], ax=ax,
            cbar_kws={"label": "Spearman ρ"})
ax.set_title("Spearman rank correlation")
fig.savefig(FIGS / "eda_3_spearman.png"); plt.close(fig)

# (d) Pair plot of the four most outcome-related inputs
top4 = rho["diabetic"].drop("diabetic").abs().nlargest(4).index.tolist()
g = sns.pairplot(data[top4 + ["diabetic"]].rename(columns=PRETTY), hue="diabetic",
                 palette=PALETTE, corner=True, plot_kws={"s": 12, "alpha": 0.6})
g.figure.suptitle("Pair plot of the four inputs most related to the outcome", y=1.02)
g.savefig(FIGS / "eda_4_pairplot.png"); plt.close(g.figure)

# ════════════════════════════════════════════════════════════════════════════
# Step 3 — model factories
# ════════════════════════════════════════════════════════════════════════════
NEG_POS = float((y == 0).sum() / (y == 1).sum())


def forest() -> "Pipeline":
    """Scale → KNN-impute → Random Forest (scaling only matters for KNN)."""
    return make_pipeline(StandardScaler(), KNNImputer(n_neighbors=5),
                         RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                                random_state=RANDOM_STATE, n_jobs=-1))


def booster(**kw) -> XGBClassifier:
    """XGBoost with native missing-value handling (no imputer)."""
    params = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                  colsample_bytree=0.8, scale_pos_weight=NEG_POS, eval_metric="logloss",
                  tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1)
    params.update(kw)
    return XGBClassifier(**params)


def metrics_at(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"threshold": thr, "accuracy": accuracy_score(y_true, pred),
            "recall": recall_score(y_true, pred), "precision": precision_score(y_true, pred),
            "specificity": tn / (tn + fp), "f1": f1_score(y_true, pred),
            "f2": fbeta_score(y_true, pred, beta=2), "roc_auc": roc_auc_score(y_true, prob),
            "pr_auc": average_precision_score(y_true, prob), "fn": fn, "fp": fp}


# ════════════════════════════════════════════════════════════════════════════
# Step 4 — how much does the split fraction matter?
# ════════════════════════════════════════════════════════════════════════════
records = []
for train_share in (0.90, 0.75, 0.70):
    for r in range(10):
        Xa, Xb, ya, yb = train_test_split(X, y, train_size=train_share, stratify=y,
                                          random_state=100 + r)
        for label, est in (("Random Forest", forest()), ("XGBoost", booster())):
            prob = est.fit(Xa, ya).predict_proba(Xb)[:, 1]
            records.append({"model": label, "split": f"{round(train_share*100)}/{round((1-train_share)*100)}",
                            "repeat": r, **metrics_at(yb, prob, 0.5)})
split_res = pd.DataFrame(records)
split_tab = split_res.pivot_table(index="split", columns="model", values=["roc_auc", "f1", "recall"],
                                  aggfunc=["mean", "std"]).round(3)
split_tab.to_csv(TABS / "split_study.csv")
print("\n[split study] mean / std over 10 repeats\n", split_tab.to_string())

fig, ax = plt.subplots(figsize=(8, 4.3))
sns.pointplot(data=split_res, x="split", y="roc_auc", hue="model", order=["90/10", "75/25", "70/30"],
              errorbar="sd", dodge=0.3, capsize=0.08, palette=["#457B9D", "#E63946"], ax=ax)
ax.set(xlabel="Train / test split (%)", ylabel="Test ROC-AUC (mean ± 1 SD)",
       title="Effect of the split fraction (10 random repeats each)")
fig.savefig(FIGS / "eval_1_split_study.png"); plt.close(fig)

# Final hold-out: 70/30 (larger test set → steadier estimate, ~80 diabetics)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y,
                                          random_state=RANDOM_STATE)

# ════════════════════════════════════════════════════════════════════════════
# Step 5 — hyperparameter tuning on the training part only
# ════════════════════════════════════════════════════════════════════════════
folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

rf_grid = {"randomforestclassifier__n_estimators": [200, 500],
           "randomforestclassifier__max_depth": [4, 6, 8, None],
           "randomforestclassifier__min_samples_leaf": [1, 3, 6],
           "randomforestclassifier__max_features": ["sqrt", 0.5]}
rf_search = GridSearchCV(forest(), rf_grid, scoring="roc_auc", cv=folds, n_jobs=-1,
                         return_train_score=True).fit(X_tr, y_tr)

xgb_dist = {"n_estimators": randint(100, 600), "learning_rate": loguniform(0.005, 0.2),
            "max_depth": randint(2, 6), "min_child_weight": randint(1, 12),
            "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.4, 0.6),
            "reg_alpha": loguniform(1e-3, 5), "reg_lambda": loguniform(0.1, 10)}
xgb_search = RandomizedSearchCV(booster(), xgb_dist, n_iter=50, scoring="roc_auc", cv=folds,
                                random_state=RANDOM_STATE, n_jobs=-1,
                                return_train_score=True).fit(X_tr, y_tr)

tuning = []
for name, s in (("Random Forest", rf_search), ("XGBoost", xgb_search)):
    i = s.best_index_
    tuning.append({"model": name, "cv_auc": s.best_score_,
                   "train_auc": s.cv_results_["mean_train_score"][i],
                   "params": {k.split("__")[-1]: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in s.best_params_.items()}})
    print(f"\n[tune] {name}: CV AUC {s.best_score_:.3f} | train AUC "
          f"{s.cv_results_['mean_train_score'][i]:.3f}\n       {tuning[-1]['params']}")
pd.DataFrame(tuning).to_csv(TABS / "tuning.csv", index=False)

# ════════════════════════════════════════════════════════════════════════════
# Step 6 — pick a recall-friendly threshold using out-of-fold predictions
# ════════════════════════════════════════════════════════════════════════════
grid_thr = np.round(np.arange(0.20, 0.71, 0.01), 2)
final, thresholds = {}, {}
for name, s in (("Random Forest", rf_search), ("XGBoost", xgb_search)):
    oof = cross_val_predict(clone(s.best_estimator_), X_tr, y_tr, cv=folds,
                            method="predict_proba")[:, 1]
    f2 = [fbeta_score(y_tr, (oof >= t).astype(int), beta=2) for t in grid_thr]
    thresholds[name] = float(grid_thr[int(np.argmax(f2))])
    final[name] = s.best_estimator_
    print(f"[threshold] {name}: best F2 at p ≥ {thresholds[name]:.2f}")

# ════════════════════════════════════════════════════════════════════════════
# Step 7 — evaluate on the 30 % hold-out
# ════════════════════════════════════════════════════════════════════════════
rows = []
for name, est in final.items():
    p_te = est.predict_proba(X_te)[:, 1]
    p_tr = est.predict_proba(X_tr)[:, 1]
    for tag, thr in (("p ≥ 0.50", 0.5), ("tuned threshold", thresholds[name])):
        m = metrics_at(y_te, p_te, thr)
        m["train_auc"] = roc_auc_score(y_tr, p_tr)
        rows.append({"model": name, "rule": tag, **m})
untuned = {"Random Forest": forest().fit(X_tr, y_tr), "XGBoost": booster().fit(X_tr, y_tr)}
for name, est in untuned.items():
    m = metrics_at(y_te, est.predict_proba(X_te)[:, 1], 0.5)
    m["train_auc"] = roc_auc_score(y_tr, est.predict_proba(X_tr)[:, 1])
    rows.append({"model": name, "rule": "untuned, p ≥ 0.50", **m})
holdout = pd.DataFrame(rows).round(3)
holdout.to_csv(TABS / "holdout_results.csv", index=False)
print("\n[holdout 30%]\n", holdout.to_string(index=False))

# (e) confusion matrices at the tuned thresholds, shown as counts and row %
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"wspace": 0.35})
for ax, (name, est) in zip(axes, final.items()):
    pred = (est.predict_proba(X_te)[:, 1] >= thresholds[name]).astype(int)
    cm = confusion_matrix(y_te, pred)
    pct = cm / cm.sum(axis=1, keepdims=True)
    labels = np.array([[f"{cm[i, j]}\n({pct[i, j]:.0%})" for j in range(2)] for i in range(2)])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Greens", cbar=False, ax=ax,
                xticklabels=["Healthy", "Diabetic"], yticklabels=["Healthy", "Diabetic"])
    ax.set(xlabel="Predicted", ylabel="Actual",
           title=f"{name}  (threshold {thresholds[name]:.2f})")
fig.savefig(FIGS / "eval_2_confusion.png"); plt.close(fig)

# (f) ROC curves with the chosen operating points marked
fig, ax = plt.subplots(figsize=(6.2, 5))
for (name, est), col in zip(final.items(), ["#457B9D", "#E63946"]):
    p = est.predict_proba(X_te)[:, 1]
    fpr, tpr, thr = roc_curve(y_te, p)
    ax.plot(fpr, tpr, color=col, label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
    k = np.argmin(np.abs(thr - thresholds[name]))
    ax.scatter(fpr[k], tpr[k], color=col, s=60, edgecolor="k", zorder=3)
ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
       title="ROC on the hold-out set (dots = operating points)")
ax.legend(loc="lower right")
fig.savefig(FIGS / "eval_3_roc.png"); plt.close(fig)

# (g) XGBoost loss per boosting round with a validation split carved out of train
X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr,
                                              random_state=RANDOM_STATE)
best_xgb = {k: v for k, v in xgb_search.best_params_.items()}
best_xgb["n_estimators"] = 1000
mon = booster(**best_xgb, early_stopping_rounds=100)
mon.set_params(eval_metric="logloss")
mon.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_val, y_val)], verbose=False)
ev = mon.evals_result()

# (h) Learning curve for the forest (score vs training-set size)
sizes, tr_sc, va_sc = learning_curve(clone(rf_search.best_estimator_), X_tr, y_tr, cv=folds,
                                     scoring="roc_auc", train_sizes=np.linspace(0.2, 1, 6),
                                     n_jobs=-1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3))
a1.plot(ev["validation_0"]["logloss"], label="Training fold", c="#457B9D")
a1.plot(ev["validation_1"]["logloss"], label="Validation fold", c="#E63946")
a1.axvline(mon.best_iteration, ls=":", c="k", label=f"Early-stop best = {mon.best_iteration}")
a1.set(xlabel="Boosting round (epoch)", ylabel="Log-loss", title="XGBoost: loss per epoch")
a1.legend()
a2.plot(sizes, tr_sc.mean(1), "o-", c="#457B9D", label="Training")
a2.plot(sizes, va_sc.mean(1), "o-", c="#E63946", label="Cross-validation")
a2.fill_between(sizes, va_sc.mean(1) - va_sc.std(1), va_sc.mean(1) + va_sc.std(1),
                color="#E63946", alpha=0.15)
a2.set(xlabel="Number of training patients", ylabel="ROC-AUC",
       title="Random Forest: learning curve")
a2.legend()
fig.savefig(FIGS / "eval_4_epochs_learning_curve.png"); plt.close(fig)
print(f"\n[curves] XGB early-stopping best round = {mon.best_iteration}; "
      f"RF CV AUC at full size = {va_sc.mean(1)[-1]:.3f} (train {tr_sc.mean(1)[-1]:.3f})")

# (i) Permutation importance on the hold-out (drop in ROC-AUC when shuffled)
imp = {}
for name, est in final.items():
    r = permutation_importance(est, X_te, y_te, scoring="roc_auc", n_repeats=20,
                               random_state=RANDOM_STATE, n_jobs=-1)
    imp[name] = pd.Series(r.importances_mean, index=[PRETTY[c] for c in INPUTS])
imp = pd.DataFrame(imp).sort_values("XGBoost")
imp.round(4).to_csv(TABS / "permutation_importance.csv")
fig, ax = plt.subplots(figsize=(8, 4.6))
imp.plot.barh(ax=ax, color=["#457B9D", "#E63946"])
ax.set(xlabel="Mean drop in hold-out ROC-AUC when the feature is shuffled",
       title="Permutation importance")
fig.savefig(FIGS / "eval_5_permutation_importance.png"); plt.close(fig)

print(f"\n[done] figures → {FIGS}\n       tables  → {TABS}")
