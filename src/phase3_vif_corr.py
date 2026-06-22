"""Phase 3: VIF multicollinearity check + correlation analysis + Checkpoint 1."""

import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

from .context import AnalysisContext
from .utils import significance_stars


def check_multicollinearity(ctx: AnalysisContext) -> AnalysisContext:
    """Execute Phase 3: VIF + correlation matrix + Checkpoint 1.

    Computes VIF for all RHS variables, Pearson correlation matrix,
    and runs the checkpoint logic. If VIF or correlation thresholds are
    violated, sets ctx.checkpoint_vif_passed = False and logs high-VIF or
    high-correlation variable pairs so the Agent can intervene.

    Args:
        ctx: AnalysisContext with finalized variables.

    Returns:
        Updated AnalysisContext with vif_results, corr_matrix, and
        checkpoint_vif_passed set.
    """
    ctx.log_step("Phase 3", "Starting VIF and correlation checks...")

    if ctx.data is None:
        ctx.log_error("Phase 3", "ctx.data is None.")
        return ctx

    df = ctx.data
    all_vars = [ctx.x] + ctx.controls
    all_vars = [v for v in all_vars if v in df.columns]

    # ── 1. VIF ────────────────────────────────────────
    vif_ok = True
    vif_dict: dict[str, float] = {}
    try:
        X_vif = df[all_vars].dropna()
        X_vif = sm.add_constant(X_vif)
        for i, var in enumerate(X_vif.columns):
            vif_val = variance_inflation_factor(X_vif.values, i)
            if var != "const":
                vif_dict[var] = round(vif_val, 2)
        ctx.vif_results = vif_dict
        ctx.log_step("Phase 3", f"VIF computed: {vif_dict}")
    except Exception as e:
        ctx.log_error("Phase 3", f"VIF computation failed: {e}")
        ctx.checkpoint_vif_passed = False
        return ctx

    # ── 2. Correlation matrix ─────────────────────────
    try:
        corr_df = df[all_vars].corr()
        ctx.corr_matrix = corr_df
    except Exception as e:
        ctx.log_error("Phase 3", f"Correlation computation failed: {e}")
        ctx.checkpoint_vif_passed = False
        return ctx

    # ── 3. Checkpoint 1: VIF threshold ────────────────
    max_vif_var = max(vif_dict, key=vif_dict.get)
    max_vif_val = vif_dict[max_vif_var]

    if max_vif_val >= ctx.config.vif_threshold:
        vif_ok = False
        high_vif = {k: v for k, v in vif_dict.items() if v >= ctx.config.vif_threshold}
        ctx.log_step("Phase 3",
                     f"[FAIL]  VIF CHECK FAILED: {high_vif}. "
                     f"Consider removing one of the high-VIF variables and returning to Phase 2.")

    # ── 4. Checkpoint 1: High pairwise correlation ────
    corr_ok = True
    ctx.high_corr_pairs = []
    cols = corr_df.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = abs(corr_df.iloc[i, j])
            if r > ctx.config.corr_threshold:
                ctx.high_corr_pairs.append(f"{cols[i]} -- {cols[j]} (r={r:.3f})")
                corr_ok = False

    if not corr_ok:
        ctx.log_step("Phase 3",
                     f"[FAIL]  CORRELATION CHECK FAILED: {ctx.high_corr_pairs}. "
                     f"Consider removing one of each pair and returning to Phase 2.")

    ctx.checkpoint_vif_passed = vif_ok and corr_ok

    if ctx.checkpoint_vif_passed:
        ctx.log_step("Phase 3", "[PASS]  Checkpoint 1 PASSED: VIF and correlation within thresholds.")
    else:
        ctx.log_step("Phase 3", "[WARN]   Checkpoint 1 FAILED. Agent should return to Phase 2 "
                     "to re-select control variables before proceeding.")

    return ctx
