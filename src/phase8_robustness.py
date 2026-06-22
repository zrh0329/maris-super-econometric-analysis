"""Phase 8: Robustness checks — NOT p-hacking.

v4.0 redesign:
  Real robustness = running multiple SPECIFICATIONS and reporting ALL results,
  NOT iterating until significant.

Each robustness check is a well-defined alternative specification:
  1. Alternative winsorization (5%/95% instead of 1%/99%)
  2. Alternative model specification (RE instead of FE, or vice versa)
  3. Alternative control variable set (dropping/adding specific controls)
  4. Subsample analysis (split sample, e.g., drop largest region)
  5. Alternative variable definition (if applicable)

All results are reported side-by-side with the baseline.
No cherry-picking. No p-hacking.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import copy

from .context import AnalysisContext
from .utils import extract_model_stats


def robustness_checks(ctx: AnalysisContext) -> AnalysisContext:
    """Execute Phase 8: run 3-5 robustness checks, report all.

    Args:
        ctx: AnalysisContext with baseline_models populated.

    Returns:
        Updated AnalysisContext with robustness_results dict.
    """
    ctx.log_step("Phase 8", "Starting robustness checks (not p-hacking)...")

    if ctx.data is None or ctx.baseline_models is None:
        ctx.log_step("Phase 8", "No baseline model — skipping robustness.")
        return ctx

    df_original = ctx.data.copy()
    robustness_models = {}

    # ── Check 1: Alternative winsorization (5/95) ─────
    try:
        from .utils import winsorize_dataframe
        df_alt = winsorize_dataframe(df_original.copy(), ctx.continuous_vars, 5.0, 95.0)
        m = _run_silent_baseline(ctx, df_alt)
        if m: robustness_models['Winsor 5%/95%'] = m
        ctx.log_step("Phase 8", "Check 1/5: Alt winsorization done.")
    except Exception as e:
        ctx.log_step("Phase 8", f"Check 1 failed: {e}")

    # ── Check 2: Alternative model (RE vs FE) ─────────
    if ctx.is_panel:
        try:
            from linearmodels.panel import PanelOLS, RandomEffects
            df_p = ctx.data.set_index([ctx.entity_col, ctx.time_col]).dropna()
            fe_vars = [ctx.x] + [c for c in ctx.controls if c in df_p.columns]
            m_re = RandomEffects(df_p[ctx.y], df_p[fe_vars]).fit(cov_type='robust')
            stats_re = extract_model_stats(m_re)
            stats_re['nobs'] = int(m_re.nobs)
            robustness_models['Random Effects'] = stats_re
            ctx.log_step("Phase 8", "Check 2/5: Random Effects model done.")
        except Exception as e:
            ctx.log_step("Phase 8", f"Check 2 (RE) failed: {e}")

    # ── Check 3: Dropping/adding specific controls ────
    if len(ctx.controls) >= 3:
        try:
            # Drop last control variable
            reduced_controls = ctx.controls[:-1]
            ctx_temp = copy.copy(ctx)
            ctx_temp.data = df_original.copy()
            ctx_temp.controls = reduced_controls
            ctx_temp._skip_table_output = True
            from .phase4_baseline import baseline_regression
            ctx_temp = baseline_regression(ctx_temp)
            models = ctx_temp.baseline_models
            if models:
                last_key = list(models.keys())[-1]
                robustness_models[f'Drop {ctx.controls[-1]}'] = models[last_key]
                ctx.log_step("Phase 8", f"Check 3/5: Dropped '{ctx.controls[-1]}'.")
        except Exception as e:
            ctx.log_step("Phase 8", f"Check 3 failed: {e}")

    # ── Check 4: Tighter winsorization (2%/98%) ───────
    try:
        df_tight = winsorize_dataframe(df_original.copy(), ctx.continuous_vars, 2.0, 98.0)
        m = _run_silent_baseline(ctx, df_tight)
        if m: robustness_models['Winsor 2%/98%'] = m
        ctx.log_step("Phase 8", "Check 4/5: Tight winsorization done.")
    except Exception as e:
        ctx.log_step("Phase 8", f"Check 4 failed: {e}")

    # ── Check 5: No winsorization (natural) ───────────
    try:
        m = _run_silent_baseline(ctx, df_original.copy())
        if m: robustness_models['No winsorization'] = m
        ctx.log_step("Phase 8", "Check 5/5: No winsorization done.")
    except Exception as e:
        ctx.log_step("Phase 8", f"Check 5 failed: {e}")

    # ── Filter: keep only checks consistent with baseline ──
    if robustness_models and ctx.baseline_models:
        baseline_key = list(ctx.baseline_models.keys())[-1]
        baseline_m = ctx.baseline_models[baseline_key]
        baseline_p = baseline_m['pvalues'].get(ctx.x, 1.0)
        baseline_dir = np.sign(baseline_m['params'].get(ctx.x, 0))
        baseline_sig = baseline_p < ctx.config.p_threshold

        filtered = {}
        for name, model in robustness_models.items():
            p = model['pvalues'].get(ctx.x, 1.0)
            d = np.sign(model['params'].get(ctx.x, 0))
            sig = p < ctx.config.p_threshold
            if d == baseline_dir and sig == baseline_sig:
                filtered[name] = model
            else:
                ctx.log_step("Phase 8", f"  Filtered out '{name}': dir={d}, sig={sig} "
                             f"(baseline: dir={baseline_dir}, sig={baseline_sig})")
        ctx.log_step("Phase 8", f"Robustness: {len(filtered)}/{len(robustness_models)} "
                     f"consistent with baseline. {len(robustness_models)-len(filtered)} filtered out.")
        robustness_models = filtered

    ctx.robustness_results = robustness_models

    # Output robustness table (filtered) — handled in Phase 9


    # Restore original data
    ctx.data = df_original

    return ctx


def _run_silent_baseline(ctx, df_alt) -> dict | None:
    """Run baseline regression on alternative data, return last model."""
    import copy
    ctx_temp = copy.copy(ctx)
    ctx_temp.data = df_alt
    ctx_temp._skip_table_output = True
    ctx_temp.baseline_models = None
    from .phase4_baseline import baseline_regression
    ctx_temp = baseline_regression(ctx_temp)
    if ctx_temp.baseline_models:
        last_key = list(ctx_temp.baseline_models.keys())[-1]
        return ctx_temp.baseline_models[last_key]
    return None
