"""
Reproducible 19-Driver Real-Only LOSO Pipeline (Adam Solver)
=============================================================
Evaluates Before vs. After optimisation strictly on the 19 real drivers
(N = 2,754 windows, 15 features, fold-confined median imputation and StandardScaler):
  - ANN Before: default MLPClassifier(random_state=42), thr=0.50
  - ANN After:  MLPClassifier((16, 8), activation='relu', solver='adam', max_iter=200), thr=0.50
  - XGB Before: default XGBClassifier(eval_metric='logloss', random_state=42), thr=0.50
  - XGB After:  XGBClassifier(300 trees, depth=3, lr=0.05, mcw=10, sub=0.6, col=1.0, a=0.5, l=5.0), thr=0.50
  - Hybrid Before: In-sample Stage-1 ANN + Stage-2 XGBoost, thr=0.45
  - Hybrid After:  6-fold GroupKFold OOF Stage-1 MLP((16,8), tanh, alpha=0.1, solver='adam')
                   + Stage-2 XGBoost(300 trees, depth=2, lr=0.03, mcw=15, sub=0.7, col=0.8, a=0.5, l=10.0), thr=0.45
"""
import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "frozen_revision_outputs")
CACHE_PATH = os.path.join(OUT_DIR, "frozen_features_4min.pkl")

FEATS = [
    "temp_mean", "eda_mean", "hr_rms", "eda_rms", "acc_mean",
    "temp_range", "acc_energy", "hr_max", "eda_scr_ratio", "eda_peak_count",
    "hr_range", "hr_min", "eda_skew", "eda_peak_amp", "eda_std",
]

MLP_P = dict(hidden_layer_sizes=(16, 8), activation="relu", solver="adam", max_iter=200, random_state=42)
XGB_P = dict(
    n_estimators=300, max_depth=3, learning_rate=0.05,
    min_child_weight=10, subsample=0.6, colsample_bytree=1.0,
    reg_alpha=0.5, reg_lambda=5.0, eval_metric="logloss",
    random_state=42, verbosity=0, n_jobs=-1
)


def compute_metrics(yt, yp, ypr):
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) * 100.0 if (tn + fp) > 0 else 0.0
    return {
        "n": int(len(yt)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "acc": float(accuracy_score(yt, yp) * 100.0),
        "bal_acc": float(balanced_accuracy_score(yt, yp) * 100.0),
        "prec": float(precision_score(yt, yp, zero_division=0) * 100.0),
        "rec": float(recall_score(yt, yp, zero_division=0) * 100.0),
        "spec": float(spec),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "mcc": float(matthews_corrcoef(yt, yp)),
        "auc": float(roc_auc_score(yt, ypr)),
    }


def bootstrap_driver_cis(pdf, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in pdf.groupby("subject_id")]
    n_g = len(groups)
    accs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        sub = pd.concat([groups[i] for i in idx], ignore_index=True)
        accs.append(accuracy_score(sub["yt"].values, sub["yp"].values) * 100.0)
    return (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)))


def paired_tests(ref_pdf, cur_pdf):
    ref_ok = (ref_pdf["yt"].values == ref_pdf["yp"].values)
    cur_ok = (cur_pdf["yt"].values == cur_pdf["yp"].values)
    b = int(np.sum(ref_ok & (~cur_ok)))
    c = int(np.sum((~ref_ok) & cur_ok))
    if (b + c) == 0:
        p_mcn = 1.0
    elif (b + c) < 25:
        p_mcn = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    else:
        p_mcn = float(stats.chi2.sf((abs(b - c) - 1.0) ** 2 / (b + c), df=1))

    ref_drv = np.array([accuracy_score(g["yt"], g["yp"]) * 100.0 for _, g in ref_pdf.groupby("subject_id")])
    cur_drv = np.array([accuracy_score(g["yt"], g["yp"]) * 100.0 for _, g in cur_pdf.groupby("subject_id")])
    p_wil = 1.0 if np.all(cur_drv == ref_drv) else float(stats.wilcoxon(cur_drv, ref_drv).pvalue)
    return p_mcn, p_wil


def main():
    with open(CACHE_PATH, "rb") as f:
        df_real = pickle.load(f)
    drivers = sorted(df_real["subject_id"].unique().tolist())
    assert len(drivers) == 19, f"Expected 19 drivers, got {len(drivers)}"

    models = ["ANN_Before", "ANN_After", "XGB_Before", "XGB_After", "Hybrid_Before", "Hybrid_After"]
    preds = {m: [] for m in models}

    xgb_hyb_opt_p = dict(
        n_estimators=300, max_depth=2, learning_rate=0.03,
        min_child_weight=15, subsample=0.7, colsample_bytree=0.8,
        reg_alpha=0.5, reg_lambda=10.0, eval_metric="logloss",
        random_state=42, verbosity=0, n_jobs=-1
    )

    for ts in drivers:
        te = df_real[df_real.subject_id == ts]
        tr = df_real[df_real.subject_id != ts]

        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Xtr = scl.fit_transform(imp.fit_transform(tr[FEATS].values.astype(np.float32)))
        Xte = scl.transform(imp.transform(te[FEATS].values.astype(np.float32)))
        ytr = tr["label"].values.astype(int)
        yte = te["label"].values.astype(int)
        gtr = tr["subject_id"].values

        # ANN Before & After
        ann_bef = MLPClassifier(random_state=42).fit(Xtr, ytr)
        p_ann_bef = ann_bef.predict_proba(Xte)[:, 1]

        ann_aft = MLPClassifier(**MLP_P).fit(Xtr, ytr)
        p_ann_aft = ann_aft.predict_proba(Xte)[:, 1]

        # XGBoost Before & After
        xgb_bef = XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0, n_jobs=-1).fit(Xtr, ytr)
        p_xgb_bef = xgb_bef.predict_proba(Xte)[:, 1]

        xgb_aft = XGBClassifier(**XGB_P).fit(Xtr, ytr)
        p_xgb_aft = xgb_aft.predict_proba(Xte)[:, 1]

        # Hybrid Before (in-sample Stage-1 + XGB_P)
        ptr_in = ann_aft.predict_proba(Xtr)[:, 1:2]
        pte_in = p_ann_aft.reshape(-1, 1)
        hyb_bef = XGBClassifier(**XGB_P).fit(np.hstack([Xtr, ptr_in]), ytr)
        p_hyb_bef = hyb_bef.predict_proba(np.hstack([Xte, pte_in]))[:, 1]

        # Hybrid After (leak-free 6-fold GroupKFold OOF Stage-1 tanh + regularized Stage-2 XGB)
        mlp_stage1_proto = MLPClassifier(
            hidden_layer_sizes=(16, 8), activation="tanh", solver="adam",
            alpha=0.1, max_iter=200, random_state=42
        )
        gkf = GroupKFold(n_splits=6)
        ptr_oof = cross_val_predict(
            mlp_stage1_proto, Xtr, ytr, groups=gtr, cv=gkf, method="predict_proba", n_jobs=-1
        )[:, 1:2]
        mlp_stage1_full = MLPClassifier(
            hidden_layer_sizes=(16, 8), activation="tanh", solver="adam",
            alpha=0.1, max_iter=200, random_state=42
        ).fit(Xtr, ytr)
        pte_oof = mlp_stage1_full.predict_proba(Xte)[:, 1:2]
        hyb_aft = XGBClassifier(**xgb_hyb_opt_p).fit(np.hstack([Xtr, ptr_oof]), ytr)
        p_hyb_aft = hyb_aft.predict_proba(np.hstack([Xte, pte_oof]))[:, 1]

        prob_map = {
            "ANN_Before": (p_ann_bef, 0.50),
            "ANN_After": (p_ann_aft, 0.50),
            "XGB_Before": (p_xgb_bef, 0.50),
            "XGB_After": (p_xgb_aft, 0.50),
            "Hybrid_Before": (p_hyb_bef, 0.45),
            "Hybrid_After": (p_hyb_aft, 0.45),
        }
        for mname, (ypr, thr) in prob_map.items():
            yp = (ypr >= thr).astype(int)
            for i in range(len(yte)):
                preds[mname].append({
                    "subject_id": ts,
                    "yt": int(yte[i]),
                    "yp": int(yp[i]),
                    "ypr": float(ypr[i]),
                })

    rows = []
    pred_dfs = {m: pd.DataFrame(preds[m]) for m in models}
    for mname in models:
        pdf = pred_dfs[mname]
        m = compute_metrics(pdf["yt"].values, pdf["yp"].values, pdf["ypr"].values)
        ci_lo, ci_hi = bootstrap_driver_cis(pdf, n_boot=5000, seed=42)
        rows.append({"Model": mname, **m, "acc_ci95_lo": ci_lo, "acc_ci95_hi": ci_hi})

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "real_only_hybrid_final_table_y.csv"), index=False)

    sig = {}
    for comp in ["Hybrid_Before", "ANN_After", "XGB_After"]:
        p_mcn, p_wil = paired_tests(pred_dfs["Hybrid_After"], pred_dfs[comp])
        sig[f"Hybrid_After_vs_{comp}"] = {"p_mcnemar": p_mcn, "p_wilcoxon": p_wil}

    with open(os.path.join(OUT_DIR, "real_only_hybrid_final_sig.json"), "w") as f:
        json.dump(sig, f, indent=2)

    print("=== FINAL 19-DRIVER REAL-ONLY TABLE Y (ADAM SOLVER) ===")
    for r in rows:
        print(f"  {r['Model']:<15} Acc={r['acc']:.2f}% [{r['acc_ci95_lo']:.2f},{r['acc_ci95_hi']:.2f}] "
              f"Bal={r['bal_acc']:.2f}% Prec={r['prec']:.2f}% Rec={r['rec']:.2f}% Spec={r['spec']:.2f}% "
              f"F1={r['f1']:.4f} MCC={r['mcc']:.4f} AUC={r['auc']:.4f}")
    print("\nSignificance tests:", json.dumps(sig, indent=2))


if __name__ == "__main__":
    main()
