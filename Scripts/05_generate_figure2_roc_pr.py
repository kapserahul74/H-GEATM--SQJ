import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "catboost", "xgboost", "lightgbm", "imbalanced-learn"])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

FEATURE_COLS = ["loc", "npm", "max_cc", "CC", "rfc", "ca", "ce", "noc", "dam", "moa", "lcom"]
sel_cols = [0, 1, 2, 4, 5, 6, 7, 8, 9]

def optimize_youden_j(y_val, p_val):
    fpr, tpr, thresholds = roc_curve(y_val, p_val)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(np.clip(thresholds[best_idx], 1e-6, 1.0 - 1e-6))

df = pd.read_csv("unified_bug_dataset_11metrics.csv").dropna(subset=FEATURE_COLS + ["bug"]).copy()
df["defective"] = (df["bug"] > 0).astype(int)
X, y = df[FEATURE_COLS].values, df["defective"].values

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=42)

sc = StandardScaler()
X_tr_s, X_va_s, X_te_s = sc.fit_transform(X_train), sc.transform(X_val), sc.transform(X_test)
X_tr_bal, y_tr_bal = SMOTE(k_neighbors=3, random_state=42).fit_resample(X_tr_s, y_train)

mlps = [MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=200, early_stopping=True, random_state=42 + k).fit(X_tr_bal[:, sel_cols], y_tr_bal) for k in range(30)]
p_va_h = sum(m.predict_proba(X_va_s[:, sel_cols])[:, 1] for m in mlps) / 30.0
p_te_h = sum(m.predict_proba(X_te_s[:, sel_cols])[:, 1] for m in mlps) / 30.0
th_h = optimize_youden_j(y_val, p_va_h)

models_plot = {"H-GEATM": (p_te_h, th_h, "#D62728", "-", 2.3)}
baselines = {
    "Random Forest": (RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1), "#FF7F0E", "--"),
    "XGBoost": (XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=-1), "#2CA02C", "-."),
    "LightGBM": (LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1), "#1F77B4", "--"),
    "CatBoost": (CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05, random_seed=42, verbose=0), "#9467BD", ":"),
    "MLP": (MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=200, early_stopping=True, random_state=42), "#8C564B", "-."),
    "SVM": (CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=2000), cv=3), "#E377C2", ":"),
    "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), "#7F7F7F", "--"),
}
for bname, (clf, col, ls) in baselines.items():
    clf.fit(X_tr_bal[:, sel_cols], y_tr_bal)
    th_b = optimize_youden_j(y_val, clf.predict_proba(X_va_s[:, sel_cols])[:, 1])
    models_plot[bname] = (clf.predict_proba(X_te_s[:, sel_cols])[:, 1], th_b, col, ls, 1.5)

plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "figure.dpi": 300})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

for mname, (p_prob, th_star, color, ls, lw) in models_plot.items():
    fpr, tpr, _ = roc_curve(y_test, p_prob)
    auc_val = roc_auc_score(y_test, p_prob)
    ax1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{mname} (AUC={auc_val:.4f})")

    prec, rec, _ = precision_recall_curve(y_test, p_prob)
    ap_val = average_precision_score(y_test, p_prob)
    ax2.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{mname} (PR-AUC={ap_val:.4f})")

    for th, marker, fc, sz in [(0.50, "o", "white", 42), (th_star, "*", color, 105)]:
        yp = (p_prob >= th).astype(int)
        tp = ((yp == 1) & (y_test == 1)).sum()
        fp = ((yp == 1) & (y_test == 0)).sum()
        fn = ((yp == 0) & (y_test == 1)).sum()
        tn = ((yp == 0) & (y_test == 0)).sum()
        ax1.scatter(fp / (fp + tn), tp / (tp + fn), facecolors=fc, edgecolors=color, marker=marker, s=sz, zorder=6, linewidths=1.3)
        ax2.scatter(tp / (tp + fn), tp / (tp + fp) if (tp + fp) > 0 else 0, facecolors=fc, edgecolors=color, marker=marker, s=sz, zorder=6, linewidths=1.3)

for ax in (ax1, ax2):
    ax.plot([], [], marker="o", linestyle="None", markerfacecolor="white", markeredgecolor="black", markersize=6, markeredgewidth=1.3, label="Static Cut-Off (θ = 0.50)")
    ax.plot([], [], marker="*", linestyle="None", color="black", markersize=9.5, label="Adaptive ATO (θ*)")
    ax.grid(True, linestyle="--", alpha=0.35)

ax1.plot([0, 1], [0, 1], color="#BBBBBB", linestyle=":", linewidth=1.0, label="Random (0.5000)")
ax1.set_xlim([0, 1]); ax1.set_ylim([0, 1.02])
ax1.set_xlabel("False Positive Rate (1 − Specificity)")
ax1.set_ylabel("True Positive Rate (Recall)")
ax1.set_title("(a) ROC Trajectories (N_test = 2,379)")
ax1.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.95)

baseline_rate = y_test.mean()
ax2.axhline(baseline_rate, color="#BBBBBB", linestyle=":", linewidth=1.0, label=f"No-Skill ({baseline_rate:.4f})")
ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])
ax2.set_xlabel("Recall (Sensitivity)")
ax2.set_ylabel("Precision")
ax2.set_title("(b) Precision–Recall Trajectories (N_test = 2,379)")
ax2.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.95)

plt.tight_layout()
plt.savefig("Figure2_ROC_PR_Refined_Cohort.png", dpi=300, bbox_inches="tight")
plt.show()
