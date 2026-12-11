import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score, average_precision_score, roc_curve
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

FEATURE_COLS = ["loc", "npm", "max_cc", "CC", "rfc", "ca", "ce", "noc", "dam", "moa", "lcom"]
SEL_COLS = [0, 1, 2, 4, 5, 6, 7, 8, 9]

def optimize_youden_j(y_val, p_val):
    fpr, tpr, thresholds = roc_curve(y_val, p_val)
    idx = int(np.argmax(tpr - fpr))
    return float(np.clip(thresholds[idx], 1e-6, 1.0 - 1e-6))

def evaluate(name, mode, th, y_true, p_prob):
    y_pred = (p_prob >= th).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    rec = recall_score(y_true, y_pred)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Model": name, "Mode": mode, "Threshold": round(th, 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(rec, 4), "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Balanced_Acc": round(balanced_accuracy_score(y_true, y_pred), 4),
        "G_Mean": round(float(np.sqrt(rec * spec)), 4),
        "MCC": round(matthews_corrcoef(y_true, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_true, p_prob), 4),
        "PR_AUC": round(average_precision_score(y_true, p_prob), 4),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }

df = pd.read_csv("data/unified_bug_dataset_11metrics.csv").dropna(subset=["bug"]).copy()
df[FEATURE_COLS] = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
X, y = df[FEATURE_COLS].values, (df["bug"] > 0).astype(int).values

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=42)

sc = StandardScaler()
X_tr_s, X_va_s, X_te_s = sc.fit_transform(X_train), sc.transform(X_val), sc.transform(X_test)
X_tr_bal, y_tr_bal = SMOTE(k_neighbors=3, random_state=42).fit_resample(X_tr_s, y_train)

mlps = [MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300, early_stopping=True, random_state=42 + k).fit(X_tr_bal[:, SEL_COLS], y_tr_bal) for k in range(30)]
p_va_h = sum(m.predict_proba(X_va_s[:, SEL_COLS])[:, 1] for m in mlps) / 30.0
p_te_h = sum(m.predict_proba(X_te_s[:, SEL_COLS])[:, 1] for m in mlps) / 30.0
th_h = optimize_youden_j(y_val, p_va_h)

rows = [evaluate("H-GEATM", "Static (0.50)", 0.50, y_test, p_te_h), evaluate("H-GEATM", "Adaptive ATO", th_h, y_test, p_te_h)]
baselines = {
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=-1),
    "LightGBM": LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1),
    "CatBoost": CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05, random_seed=42, verbose=0),
    "MLP": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300, early_stopping=True, random_state=42),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}
for name, clf in baselines.items():
    clf.fit(X_tr_bal[:, SEL_COLS], y_tr_bal)
    th_b = optimize_youden_j(y_val, clf.predict_proba(X_va_s[:, SEL_COLS])[:, 1])
    p_te_b = clf.predict_proba(X_te_s[:, SEL_COLS])[:, 1]
    rows.extend([evaluate(name, "Static (0.50)", 0.50, y_test, p_te_b), evaluate(name, "Adaptive ATO", th_b, y_test, p_te_b)])

pd.DataFrame(rows).to_csv("results/Table7_HeldOut_Test.csv", index=False)
print("Saved results/Table7_HeldOut_Test.csv")
