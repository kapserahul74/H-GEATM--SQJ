import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score, average_precision_score, roc_curve
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

FEATURE_COLS = ["loc", "npm", "max_cc", "CC", "rfc", "ca", "ce", "noc", "dam", "moa", "lcom"]
SEL_COLS = [0, 1, 2, 4, 5, 6, 7, 8, 9]

def optimize_youden_j(y_val, p_val):
    fpr, tpr, thresholds = roc_curve(y_val, p_val)
    return float(np.clip(thresholds[int(np.argmax(tpr - fpr))], 1e-6, 1.0 - 1e-6))

df = pd.read_csv("data/unified_bug_dataset_11metrics.csv").dropna(subset=FEATURE_COLS + ["bug"]).copy()
X, y = df[FEATURE_COLS].values, (df["bug"] > 0).astype(int).values
rskf = RepeatedStratifiedKFold(n_splits=9, n_repeats=2, random_state=42)

trial_rows = []
for fold_id, (tr_idx, te_idx) in enumerate(rskf.split(X, y)):
    X_tr, X_va, y_tr, y_va = train_test_split(X[tr_idx], y[tr_idx], test_size=0.15, stratify=y[tr_idx], random_state=42 + fold_id)
    X_te, y_te = X[te_idx], y[te_idx]
    sc = StandardScaler()
    X_tr_s, X_va_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_va), sc.transform(X_te)
    X_bal, y_bal = SMOTE(k_neighbors=3, random_state=42 + fold_id).fit_resample(X_tr_s, y_tr)

    mlps = [MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=200, early_stopping=True, random_state=100 * fold_id + k).fit(X_bal[:, SEL_COLS], y_bal) for k in range(30)]
    models = {"H-GEATM": (sum(m.predict_proba(X_va_s[:, SEL_COLS])[:, 1] for m in mlps) / 30.0, sum(m.predict_proba(X_te_s[:, SEL_COLS])[:, 1] for m in mlps) / 30.0)}

    clfs = {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1),
        "CatBoost": CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05, random_seed=42, verbose=0),
        "MLP": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=200, early_stopping=True, random_state=42),
        "SVM": CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=2000), cv=3),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }
    for mname, clf in clfs.items():
        clf.fit(X_bal[:, SEL_COLS], y_bal)
        models[mname] = (clf.predict_proba(X_va_s[:, SEL_COLS])[:, 1], clf.predict_proba(X_te_s[:, SEL_COLS])[:, 1])

    for mname, (p_va, p_te) in models.items():
        th_star = optimize_youden_j(y_va, p_va)
        for mode, th in [("Static 0.50", 0.50), ("Adaptive ATO", th_star)]:
            yp = (p_te >= th).astype(int)
            rec = recall_score(y_te, yp)
            tn = ((yp == 0) & (y_te == 0)).sum()
            fp = ((yp == 1) & (y_te == 0)).sum()
            trial_rows.append({
                "Fold": fold_id, "Model": mname, "Mode": mode,
                "Recall": rec, "Precision": precision_score(y_te, yp, zero_division=0),
                "F1": f1_score(y_te, yp, zero_division=0),
                "Balanced_Acc": balanced_accuracy_score(y_te, yp),
                "G_Mean": np.sqrt(rec * (tn / (tn + fp))),
                "MCC": matthews_corrcoef(y_te, yp),
                "ROC_AUC": roc_auc_score(y_te, p_te),
                "PR_AUC": average_precision_score(y_te, p_te),
            })

tdf = pd.DataFrame(trial_rows)
tdf.to_csv("results/Table8_CV_18Trials.csv", index=False)

stat_rows = []
for mname in tdf["Model"].unique():
    for metric in ["Recall", "F1", "Balanced_Acc", "G_Mean"]:
        s_vals = tdf[(tdf["Model"] == mname) & (tdf["Mode"] == "Static 0.50")][metric].values
        a_vals = tdf[(tdf["Model"] == mname) & (tdf["Mode"] == "Adaptive ATO")][metric].values
        w_stat, p_val = wilcoxon(a_vals, s_vals)
        n = len(s_vals)
        r_rb = 1.0 - (2.0 * w_stat) / (n * (n + 1) / 2.0)
        cliff = sum((a > s) - (a < s) for a in a_vals for s in s_vals) / (n * n)
        stat_rows.append({"Model": mname, "Metric": metric, "Static_Mean": round(s_vals.mean(), 4), "Adaptive_Mean": round(a_vals.mean(), 4), "Wilcoxon_W": w_stat, "Raw_p": p_val, "Rank_Biserial_r": round(r_rb, 4), "Cliffs_Delta": round(cliff, 4)})

sdf = pd.DataFrame(stat_rows).sort_values("Raw_p").reset_index(drop=True)
sdf["Holm_Adj_p"] = np.minimum(1.0, np.maximum.accumulate(sdf["Raw_p"] * (len(sdf) - np.arange(len(sdf)))))
sdf.to_csv("results/Table9_Statistical_Validation_32Rows.csv", index=False)
print("Saved Table 8 and Table 9")
