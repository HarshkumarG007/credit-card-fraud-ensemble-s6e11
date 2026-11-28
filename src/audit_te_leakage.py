import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import add_row_features, fit_transform_fold_features
from utils import DATA_DIR, SEED, get_cv_splits


def main() -> None:
    print("=== AUDIT: raw+E2_only INNER-OOF LOG-ODDS TE LEAKAGE & SMOOTHING CHECK ===", flush=True)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["is_fraud"].astype(np.int32).values
    features = [c for c in test.columns if c != "id"]

    df_row = add_row_features(train[features], use_group_a=False, use_group_b=False)
    df_te_row = add_row_features(test[features], use_group_a=False, use_group_b=False)
    splits = get_cv_splits(y)
    tr_idx, va_idx = splits[0]

    X_tr_raw = df_row.iloc[tr_idx]
    y_tr = y[tr_idx]
    X_va_raw = df_row.iloc[va_idx]
    y_va = y[va_idx]

    # Run 1: With X_test passed
    tr1, va1, te1 = fit_transform_fold_features(
        X_tr_raw, y_tr, X_va_raw, df_te_row,
        use_group_c=False, use_group_d=False, use_group_e_freq=False, use_group_e_te=True, seed=SEED,
    )
    # Run 2: With X_test=None and shuffled X_va
    va_shuf_idx = np.random.default_rng(123).permutation(len(X_va_raw))
    tr2, va2_shuf, _ = fit_transform_fold_features(
        X_tr_raw, y_tr, X_va_raw.iloc[va_shuf_idx], None,
        use_group_c=False, use_group_d=False, use_group_e_freq=False, use_group_e_te=True, seed=SEED,
    )
    inv_perm = np.argsort(va_shuf_idx)
    va2 = va2_shuf.iloc[inv_perm].reset_index(drop=True)
    va1_reset = va1.reset_index(drop=True)

    te_cols = [c for c in tr1.columns if c.startswith("te_")]
    max_tr_diff = max(float(np.max(np.abs(tr1[c].values - tr2[c].values))) for c in te_cols)
    max_va_diff = max(float(np.max(np.abs(va1_reset[c].values - va2[c].values))) for c in te_cols)
    print(f"1. Test/Val invariance check -> max |tr1 - tr2| = {max_tr_diff:.1e}, max |va1 - va2| = {max_va_diff:.1e}")
    assert max_tr_diff == 0.0 and max_va_diff == 0.0, "Leakage or order dependence detected!"

    # Run 3: Target permutation test on y_tr (if inner-OOF leaks y_tr memorization or index misalignment, AUC != 0.50)
    rng = np.random.default_rng(999)
    y_tr_perm = rng.permutation(y_tr)
    tr_p, va_p, _ = fit_transform_fold_features(
        X_tr_raw, y_tr_perm, X_va_raw, None,
        use_group_c=False, use_group_d=False, use_group_e_freq=False, use_group_e_te=True, seed=SEED,
    )
    print("\n2. Empirical-Bayes range & real vs. permuted-label AUC per TE column:")
    print(f"{'TE Column':20s} | {'tr_min':>7s} {'tr_max':>7s} | {'va_min':>7s} {'va_max':>7s} | {'te_zero%':>8s} | {'Real AUC':>8s} | {'Perm AUC':>8s}")
    for c in te_cols:
        real_auc = roc_auc_score(y_va, va1[c].values)
        real_auc = max(real_auc, 1.0 - real_auc)
        perm_auc = roc_auc_score(y_va, va_p[c].values)
        perm_auc = max(perm_auc, 1.0 - perm_auc)
        te_exact_zero = float((te1[c].values == 0.0).mean() * 100.0)
        print(
            f"{c:20s} | {tr1[c].min():7.3f} {tr1[c].max():7.3f} | "
            f"{va1[c].min():7.3f} {va1[c].max():7.3f} | {te_exact_zero:7.2f}% | {real_auc:8.5f} | {perm_auc:8.5f}"
        )
        assert np.isfinite(tr1[c].values).all() and np.isfinite(va1[c].values).all() and np.isfinite(te1[c].values).all()

    # Check in-fold leakage check: compare tr1 vs va1 AUC (with real labels) — inner OOF should match va1 closely
    print("\n3. Inner-OOF vs Outer-Val AUC parity check (verifies no in-fold target memorization):")
    for c in ["te_customer_age", "te_mrs_bin2", "te_am_cvv_rsum"]:
        tr_auc = roc_auc_score(y_tr, tr1[c].values)
        va_auc = roc_auc_score(y_va, va1[c].values)
        print(f"  {c:20s}: inner-OOF tr AUC={tr_auc:.5f} vs held-out va AUC={va_auc:.5f} (diff={tr_auc - va_auc:+.5f})")


if __name__ == "__main__":
    main()
