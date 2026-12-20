# Reproducible 19-Driver Real-Only Package (`adam` Solver)

This folder is a self-contained, reproducible package for the **19-driver Real-Only LOSO** evaluation (`N = 2,754` windows, 15 features, fold-confined imputation and scaling).

## 1. Folder Contents
- `run_real_only_hybrid_final.py`: Standalone reproducible script evaluating Before vs. After optimisation for Standalone ANN (`adam`), Standalone XGBoost, and Hybrid ANN–XGBoost (6-fold `GroupKFold` OOF Stage-1 + regularized Stage-2 XGBoost).
- `final_comparison_and_real_only_tables.md`: Complete Table X and Table Y.
- `frozen_revision_outputs/frozen_features_4min.pkl`: Pre-extracted 19-driver feature cache (`2,754` windows, `19` drivers). No raw dataset is required on another PC.
- `frozen_revision_outputs/real_only_hybrid_final_table_y.csv` & `real_only_hybrid_final_sig.json`: Generated metrics and significance test outputs.

## 2. How to Run on Any PC
```bash
pip install numpy pandas scipy scikit-learn xgboost
cd reproducible_real_only_adam_package
python3 run_real_only_hybrid_final.py
```

## 3. Expected Verified Output (`run_real_only_hybrid_final.py`, 19 Real Drivers, `adam` Solver)

| Model | Thr | Accuracy (%) [95% CI] | Bal. Acc (%) | Prec (%) | Rec (%) | Spec (%) | F1 | MCC | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid ANN–XGBoost (OOF)** | 0.45 | **80.17** [73.27, 86.62] | 80.54 | 89.89 | 69.41 | 91.67 | 0.7833 | 0.6234 | 0.8488 |
| **Standalone ANN (16, 8)** | 0.50 | 77.92 [71.00, 84.51] | 78.28 | 87.07 | 67.23 | 89.34 | 0.7587 | 0.5774 | 0.8255 |
| **Standalone XGBoost** | 0.50 | 77.71 [70.01, 85.00] | 78.07 | 87.00 | 66.81 | 89.34 | 0.7558 | 0.5736 | 0.8290 |

- **Significance (`Hybrid_After` vs. `Hybrid_Before` `75.67%`):** `p_McNemar = 2.25e-10`, `p_Wilcoxon = 0.0065`.
