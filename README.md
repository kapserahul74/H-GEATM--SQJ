# H-GEATM: Genetic Ensemble Learning with Post-Hoc Youden's *J* Threshold Calibration for Imbalanced Software Defect Prediction

[![License: CC BY 4.0](https://shields.io)](https://creativecommons.org)
[![Python 3.10+](https://shields.io)](https://python.org)
[![Journal](https://shields.io)](https://springer.com)

Official replication package, Python Abstract Syntax Tree (AST) extraction scripts, commit-mining pipeline, and empirical result artifacts accompanying the manuscript:

> **Rahul Kapse** and **Dr. Bharati Harsoor**, *"H-GEATM: Genetic Ensemble Learning with Post-Hoc Youden's J Threshold Calibration for Imbalanced Software Defect Prediction"*, submitted to ***Software Quality Journal (SQJ)*** (2026).

---

## 1. Overview & Architecture

Conventional software defect predictors enforce a rigid `0.50` probability threshold that routinely suppresses minority-class fault detection in skewed software repositories. **H-GEATM** decouples rank-order probability estimation from operational decision-boundary calibration through three sequential stages:

1. **Evolutionary Wrapper Feature Selection (GA):** A 15-generation tournament-selection Genetic Algorithm (`K = 30` chromosomes, `p_c = 0.80`, `p_m = 0.05`) that prunes collinear complexity and cohesion attributes (`CC`, `lcom`) to isolate 9 discriminative structural metrics (`loc`, `npm`, `max_cc`, `rfc`, `ca`, `ce`, `noc`, `dam`, `moa`).
2. **Leak-Free Balancing & Soft-Voting Ensemble:** Z-score standardization and `SMOTE (k = 3)` fitted strictly within training splits, paired with arithmetic posterior probability averaging across the final generation (`K = 30`) of two-layer ReLU Multilayer Perceptrons (`(100, 50)`).
3. **Exact Order-Statistic Youden's *J* Calibration (ATO):** A deterministic `O(n_val log n_val)` empirical order-statistic scan on validation predictions (`D_val`) maximizing Youden's *J* (`TPR - FPR`) without retraining base estimators.

---

## 2. Repository Structure

```text
H-GEATM-SQJ-Replication/
├── README.md                                       # Replication guide and repository documentation
├── requirements.txt                                # Exact Python package dependencies
├── data/
│   ├── unified_bug_dataset_11metrics.csv           # Aligned 11-metric Java/OO cohort (N = 15,521; complete-case N = 11,894)
│   └── python_commit_mined_652.csv                 # Commit-labeled Flask, NumPy, and Pandas modules (N = 652)
├── scripts/
│   ├── 01_extract_python_ast_commits.py            # Automated AST extractor & 350-commit bug-fix label miner
│   ├── 02_heldout_ablation_and_baselines.py        # Leak-free 3-way split, Table 3 (Ablation) & Table 7 (Held-Out Test)
│   ├── 03_repeated_cv_and_wilcoxon.py              # 9-fold x 2 (18-trial) CV, Table 8, & Table 9 (Holm-Bonferroni + Cliff's Delta)
│   ├── 04_python_benchmark_eval.py                 # Out-of-sample commit-mined Python evaluation (Table 10)
│   └── 05_generate_figure2_roc_pr.py               # 300-DPI side-by-side ROC & Precision-Recall trajectories (Figure 2)
└── results/
    ├── Table3_Ablation.csv                         # Architectural component ablation (N_test = 3,105)
    ├── Table7_HeldOut_Test.csv                     # Static 0.50 vs. Adaptive ATO across 8 models (N_test = 3,105)
    ├── Table8_CV_18Trials.csv                      # 9-fold x 2 repeated CV summary (N = 11,894)
    ├── Table9_Statistical_Validation_32Rows.csv    # Paired Wilcoxon W, Holm-Bonferroni p, r_rb, & Cliff's Delta
    ├── Table10_Python_RealBugs_HeldOut.csv         # Commit-mined Python benchmark results (N_test = 131)
    └── Figure2_ROC_PR_Refined_Cohort.png           # Publication figure (300 DPI)
