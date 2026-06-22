"""Phase 7: Heterogeneity analysis -- subsample regressions and
coefficient comparison for up to 3 grouping variables.

v3.0: Supports up to 3 heterogeneity variables simultaneously.
Outputs a table for each heterogeneity variable immediately.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .context import AnalysisContext
from .utils import extract_model_stats


def heterogeneity_analysis(ctx: AnalysisContext) -> AnalysisContext:
    """Execute Phase 7 for up to 3 heterogeneity variables.

    Collects heterogeneity variables from:
        1. ctx.heterogeneity_var (legacy, single)
        2. ctx.heterogeneity_vars (new, list)
        3. ctx.config.heterogeneity_vars (from config)

    Runs full heterogeneity analysis for each variable, outputting
    a table immediately after each variable's analysis.

    Args:
        ctx: AnalysisContext with heterogeneity variables configured.

    Returns:
        Updated AnalysisContext with heterogeneity_results.
    """
    ctx.log_step("Phase 7", "Starting heterogeneity analysis (up to 3 variables)...")

    if ctx.data is None:
        ctx.log_error("Phase 7", "ctx.data is None.")
        return ctx

    # Collect all heterogeneity variables (deduplicate, max 3)
    het_vars = _collect_het_vars(ctx)
    if not het_vars:
        ctx.log_step("Phase 7", "No heterogeneity variable specified. Skipping.")
        ctx.heterogeneity_results = {}
        return ctx

    ctx.log_step("Phase 7", f"Heterogeneity variables to analyze: {het_vars}")

    all_het_results: dict[str, dict] = {}
    df_base = ctx.data.dropna(subset=[ctx.y, ctx.x] + ctx.controls)

    for het_var in het_vars:
        if het_var not in df_base.columns:
            # Check if variable was dropped during preprocessing
            if het_var in ctx.dropped_columns:
                ctx.log_step("Phase 7", f"'{het_var}' was dropped in Phase 0 (empty/constant column). "
                             f"Valid numeric columns available for heterogeneity: "
                             f"{[c for c in df_base.select_dtypes(include='number').columns if c not in [ctx.y, ctx.x] and c not in ctx.controls][:8]}")
            else:
                ctx.log_step("Phase 7", f"'{het_var}' not in data. Skipping.")
            continue

        ctx.log_step("Phase 7", f"--- Analyzing heterogeneity: '{het_var}' ---")
        het_result = _analyze_one_het_var(ctx, df_base, het_var)
        all_het_results[het_var] = het_result

        # Phase 9 handles output (centralized)
        pass

    ctx.heterogeneity_results = all_het_results
    return ctx


def _collect_het_vars(ctx) -> list[str]:
    """Collect up to 3 unique heterogeneity variables."""
    result = []
    # Legacy single variable
    if ctx.heterogeneity_var and ctx.heterogeneity_var not in result:
        result.append(ctx.heterogeneity_var)
    # New list
    for v in ctx.heterogeneity_vars:
        if v not in result:
            result.append(v)
    # Config list
    for v in ctx.config.heterogeneity_vars:
        if v not in result:
            result.append(v)
    return result[:3]  # max 3


def _analyze_one_het_var(ctx, df: pd.DataFrame, h_var: str) -> dict:
    """Run heterogeneity for one variable."""
    het_result: dict = {}
    df = df.dropna(subset=[h_var])

    h_series = df[h_var]
    unique_vals = h_series.dropna().unique()

    if len(unique_vals) == 2 and set(unique_vals).issubset({0, 1}):
        groups = {0: f"{h_var}=0", 1: f"{h_var}=1"}
        group_col = h_var
        ctx.log_step("Phase 7", f"  Binary: groups={groups}")
    elif len(unique_vals) <= 10:
        groups = {v: f"{h_var}={v}" for v in sorted(unique_vals)}
        group_col = h_var
        ctx.log_step("Phase 7", f"  Categorical ({len(groups)} groups)")
    else:
        median = h_series.median()
        df = df.copy()
        df['_het_group'] = (h_series > median).astype(int)
        groups = {0: f"{h_var} <= median", 1: f"{h_var} > median"}
        group_col = '_het_group'
        ctx.log_step("Phase 7", f"  Continuous: median split at {median:.3f}")

    # Group-specific regressions
    all_x_vars = [ctx.x] + [c for c in ctx.controls if c in df.columns]
    group_models = {}

    for g_val, g_label in groups.items():
        g_df = df[df[group_col] == g_val]
        if len(g_df) < 30:
            ctx.log_step("Phase 7", f"  {g_label}: too few obs ({len(g_df)}). Skipped.")
            continue
        try:
            X = sm.add_constant(g_df[all_x_vars])
            m = sm.OLS(g_df[ctx.y], X).fit(cov_type='HC1')
            group_models[g_label] = extract_model_stats(m)
            group_models[g_label]['nobs'] = len(g_df)
            ctx.log_step("Phase 7", f"  {g_label} (n={len(g_df)}): "
                         f"{ctx.x} coef={m.params.get(ctx.x,np.nan):.4f}, "
                         f"p={m.pvalues.get(ctx.x,np.nan):.4f}")
        except Exception as e:
            ctx.log_step("Phase 7", f"  {g_label}: regression failed: {e}")

    het_result['group_models'] = group_models
    het_result['heterogeneity_variable'] = h_var

    # Chow-type test (2-group case only)
    if len(groups) == 2:
        try:
            df_test = df.copy()
            if group_col == h_var:
                df_test['_het_d'] = df_test[group_col]
            else:
                df_test['_het_d'] = df_test[group_col]

            interacted_vars = []
            for v in all_x_vars:
                df_test[f'{v}_x_het'] = df_test[v] * df_test['_het_d']
                interacted_vars.append(f'{v}_x_het')

            full_vars = all_x_vars + ['_het_d'] + interacted_vars
            X_full = sm.add_constant(df_test[full_vars].dropna())
            y_full = df_test.loc[X_full.index, ctx.y]
            full_model = sm.OLS(y_full, X_full).fit(cov_type='HC1')
            wald = full_model.wald_test(interacted_vars, use_f=True)
            het_result['chow_pvalue'] = float(wald.pvalue)
            het_result['chow_statistic'] = float(wald.statistic)
            ctx.log_step("Phase 7", f"  Chow test: F={het_result['chow_statistic']:.3f}, "
                         f"p={het_result['chow_pvalue']:.4f} -- "
                         f"{'Significant' if het_result['chow_pvalue'] < ctx.config.p_threshold else 'Not significant'}")
        except Exception as e:
            ctx.log_step("Phase 7", f"  Chow test failed: {e}")

    return het_result
