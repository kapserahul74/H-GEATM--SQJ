import ast, os, re, subprocess, warnings
from pathlib import PureWindowsPath
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    balanced_accuracy_score, matthews_corrcoef, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
FEATURE_COLS = ["loc", "npm", "max_cc", "CC", "rfc", "ca", "ce", "noc", "dam", "moa", "lcom"]
sel_cols = [0, 1, 2, 4, 5, 6, 7, 8, 9]
BUG_PATTERN = re.compile(r"\b(fix|fixes|fixed|bug|defect|issue|patch|error|crash)\b", re.I)

def optimize_youden_j(y_val, p_val):
    fpr, tpr, thresholds = roc_curve(y_val, p_val)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(np.clip(thresholds[best_idx], 1e-6, 1.0 - 1e-6)), float(j_scores[best_idx])

def compute_9_metrics(y_true, p_prob, th):
    y_pred = (p_prob >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Threshold": round(th, 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(tpr, 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Balanced_Acc": round(balanced_accuracy_score(y_true, y_pred), 4),
        "G_Mean": round(float(np.sqrt(tpr * tnr)), 4),
        "MCC": round(matthews_corrcoef(y_true, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_true, p_prob), 4),
        "PR_AUC": round(average_precision_score(y_true, p_prob), 4),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)
    }

def get_baselines(seed=42):
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=seed, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=seed, verbose=-1, n_jobs=-1),
        "CatBoost": CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05, random_seed=seed, verbose=0),
        "MLP": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=200, early_stopping=True, random_state=seed),
        "SVM": CalibratedClassifierCV(LinearSVC(random_state=seed, max_iter=2000), cv=3),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
    }

def _cc(node):
    cc = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.Assert, ast.IfExp, ast.comprehension)):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc

def extract_11_ast(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    loc = sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    npm = sum(1 for f in funcs if not f.name.startswith("_"))
    f_ccs = [_cc(f) for f in funcs] if funcs else [1]
    calls = {n.func.id if isinstance(n.func, ast.Name) else n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))}
    imports = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            imports.add(n.module.split(".")[0])
    defined = {c.name for c in classes} | {f.name for f in funcs}
    ca = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in defined)
    noc = sum(len(c.bases) for c in classes)
    all_a, priv_a = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
            all_a.add(n.attr)
            if n.attr.startswith("_") and not n.attr.startswith("__"):
                priv_a.add(n.attr)
    dam = round(len(priv_a) / len(all_a), 4) if all_a else 0.0
    moa = sum(1 for c in classes for item in c.body if isinstance(item, ast.AnnAssign) or (isinstance(item, ast.Assign) and isinstance(item.value, ast.Call)))
    m_sets = [{n.attr for n in ast.walk(f) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"} for f in funcs]
    p_dis, q_sh = 0, 0
    for i in range(len(m_sets)):
        for j in range(i + 1, len(m_sets)):
            if m_sets[i].isdisjoint(m_sets[j]): p_dis += 1
            else: q_sh += 1
    return {"loc": loc, "npm": npm, "max_cc": max(f_ccs), "CC": sum(f_ccs), "rfc": len(funcs) + len(calls), "ca": ca, "ce": len(imports), "noc": noc, "dam": dam, "moa": moa, "lcom": max(0, p_dis - q_sh)}

import shutil

GH = "https://github.com"
repos = {
    "Flask": "/".join([GH, "pallets", "flask.git"]),
    "NumPy": "/".join([GH, "numpy", "numpy.git"]),
    "Pandas": "/".join([GH, "pandas-dev", "pandas.git"]),
}

rows = []
for proj, url in repos.items():
    ldir = f"/content/{proj}"
    if os.path.exists(ldir) and not os.path.exists(os.path.join(ldir, ".git")):
        shutil.rmtree(ldir)
    if not os.path.exists(ldir):
        subprocess.run(["git", "clone", "--depth", "400", url, ldir], check=True)
    log_out = subprocess.check_output(
        ["git", "-C", ldir, "log", "-n", "350", "--no-merges", "--name-only", "--pretty=format:COMMIT_MSG:%s"],
        text=True, errors="ignore"
    )
    buggy = set()
    is_bug = False
    for line in log_out.splitlines():
        if line.startswith("COMMIT_MSG:"):
            is_bug = bool(BUG_PATTERN.search(line[11:]))
        elif is_bug and line.strip().endswith(".py"):
            buggy.add(PureWindowsPath(line.strip()).as_posix())

    for root, _, files in os.walk(ldir):
        if any(s in root for s in ["/tests", "/test", "__pycache__", "/doc"]):
            continue
        for fn in files:
            if not fn.endswith(".py") or fn.startswith("test_"):
                continue
            fp = os.path.join(root, fn)
            rel = PureWindowsPath(os.path.relpath(fp, ldir)).as_posix()
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                m = extract_11_ast(f.read())
            if m is not None:
                m["project"] = proj
                m["defective"] = 1 if rel in buggy else 0
                rows.append(m)

py_df = pd.DataFrame(rows)
py_df.to_csv("Python_Flask_NumPy_Pandas_RealBugs.csv", index=False)
print(f"Python Real-Bug Dataset: N={len(py_df)} | Defective={py_df['defective'].sum()} ({py_df['defective'].mean():.2%})")

Xp, yp = py_df[FEATURE_COLS].values, py_df["defective"].values
Xp_temp, Xp_test, yp_temp, yp_test = train_test_split(Xp, yp, test_size=0.20, stratify=yp, random_state=42)
Xp_train, Xp_val, yp_train, yp_val = train_test_split(Xp_temp, yp_temp, test_size=0.1765, stratify=yp_temp, random_state=42)

scp = StandardScaler()
Xp_tr_s, Xp_va_s, Xp_te_s = scp.fit_transform(Xp_train), scp.transform(Xp_val), scp.transform(Xp_test)
Xp_tr_bal, yp_tr_bal = SMOTE(k_neighbors=min(3, int(yp_train.sum()) - 1), random_state=42).fit_resample(Xp_tr_s, yp_train)

py_mlps = [MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=200, early_stopping=True, random_state=42 + k).fit(Xp_tr_bal[:, sel_cols], yp_tr_bal) for k in range(30)]
p_py_va = sum(m.predict_proba(Xp_va_s[:, sel_cols])[:, 1] for m in py_mlps) / 30.0
p_py_te = sum(m.predict_proba(Xp_te_s[:, sel_cols])[:, 1] for m in py_mlps) / 30.0
th_py, _ = optimize_youden_j(yp_val, p_py_va)

py_results = [
    {"Model": "H-GEATM (Static 0.50)", **compute_9_metrics(yp_test, p_py_te, 0.50)},
    {"Model": "H-GEATM (Adaptive ATO)", **compute_9_metrics(yp_test, p_py_te, th_py)},
]
for name, clf in get_baselines(42).items():
    clf.fit(Xp_tr_bal[:, sel_cols], yp_tr_bal)
    th_b, _ = optimize_youden_j(yp_val, clf.predict_proba(Xp_va_s[:, sel_cols])[:, 1])
    p_b = clf.predict_proba(Xp_te_s[:, sel_cols])[:, 1]
    py_results.append({"Model": f"{name} (Static 0.50)", **compute_9_metrics(yp_test, p_b, 0.50)})
    py_results.append({"Model": f"{name} (Adaptive ATO)", **compute_9_metrics(yp_test, p_b, th_b)})

py_table = pd.DataFrame(py_results)
py_table.to_csv("Table_Python_RealBugs_HeldOut.csv", index=False)
print("\n=== PYTHON REAL-BUG BENCHMARK (FLASK + NUMPY + PANDAS) ===")
print(py_table.to_string(index=False))
