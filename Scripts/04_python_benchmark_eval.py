import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from importlib.machinery import SourceFileLoader

mod = SourceFileLoader("eval_mod", "scripts/02_heldout_ablation_and_baselines.py").load_module()
FEATURE_COLS, SEL_COLS = mod.FEATURE_COLS, mod.SEL_COLS

df = pd.read_csv("data/python_commit_mined_652.csv")
X, y = df[FEATURE_COLS].values, df["defective"].values

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=42)

sc = StandardScaler()
X_tr_s, X_va_s, X_te_s = sc.fit_transform(X_train), sc.transform(X_val), sc.transform(X_test)
X_tr_bal, y_tr_bal = SMOTE(k_neighbors=3, random_state=42).fit_resample(X_tr_s, y_train)

mlps = [MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300, early_stopping=True, random_state=42 + k).fit(X_tr_bal[:, SEL_COLS], y_tr_bal) for k in range(30)]
p_va_h = sum(m.predict_proba(X_va_s[:, SEL_COLS])[:, 1] for m in mlps) / 30.0
p_te_h = sum(m.predict_proba(X_te_s[:, SEL_COLS])[:, 1] for m in mlps) / 30.0
th_h = mod.optimize_youden_j(y_val, p_va_h)

rows = [mod.evaluate("H-GEATM", "Static (0.50)", 0.50, y_test, p_te_h), mod.evaluate("H-GEATM", "Adaptive ATO", th_h, y_test, p_te_h)]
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
    th_b = mod.optimize_youden_j(y_val, clf.predict_proba(X_va_s[:, SEL_COLS])[:, 1])
    p_te_b = clf.predict_proba(X_te_s[:, SEL_COLS])[:, 1]
    rows.extend([mod.evaluate(name, "Static (0.50)", 0.50, y_test, p_te_b), mod.evaluate(name, "Adaptive ATO", th_b, y_test, p_te_b)])

pd.DataFrame(rows).to_csv("results/Table10_Python_RealBugs_HeldOut.csv", index=False)
print("Saved results/Table10_Python_RealBugs_HeldOut.csv")
