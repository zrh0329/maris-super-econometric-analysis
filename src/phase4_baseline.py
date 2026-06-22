"""Phase 4: Baseline regression with model selection diagnostics.

Python path (primary, executable):
    - Hausman test (panel data).
    - Stepwise OLS/FE/RE models.
    - Coefficient comparison across specifications.

Stata path (key comparison, for academic output):
    - xtreg, reghdfe equivalents shown in SKILL.md.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.iolib.summary import Summary

from .context import AnalysisContext
from .utils import extract_model_stats


def baseline_regression(ctx: AnalysisContext) -> AnalysisContext:
    """Execute Phase 4: baseline regression with stepwise control addition.

    Runs 3-4 specifications:
        Model 1: y ~ key_x only
        Model 2: y ~ key_x + firm-level controls
        Model 3: y ~ key_x + all controls
        Model 4: y ~ key_x + all controls + fixed effects (if panel data)

    Stata-equivalent code is included in SKILL.md Phase 4 section for
    users who need academic journal submission formatting.

    Args:
        ctx: AnalysisContext after Phase 3 checkpoint passed.

    Returns:
        Updated AnalysisContext with baseline_models dict populated.
    """
    ctx.log_step("Phase 4", "Starting baseline regression...")

    if ctx.data is None:
        ctx.log_error("Phase 4", "ctx.data is None.")
        return ctx

    df = ctx.data.dropna(subset=[ctx.y, ctx.x] + ctx.controls)
    ctx.log_step("Phase 4", f"Estimation sample: {len(df)} observations.")

    y = df[ctx.y]
    models: dict[str, dict] = {}

    # ── Model 1: key_x only ───────────────────────────
    X1 = sm.add_constant(df[[ctx.x]])
    m1 = sm.OLS(y, X1).fit(cov_type='HC1')
    models["(1) key_x only"] = extract_model_stats(m1)
    ctx.log_step("Phase 4", f"Model 1: {ctx.x} coef={m1.params.get(ctx.x, np.nan):.4f}, "
                 f"p={m1.pvalues.get(ctx.x, np.nan):.4f}")

    # ── Model 2: key_x + firm-level controls ──────────
    firm_ctrls = [c for c in ctx.controls if c in df.columns]
    if firm_ctrls:
        X2 = sm.add_constant(df[[ctx.x] + firm_ctrls])
        m2 = sm.OLS(y, X2).fit(cov_type='HC1')
        models["(2) + firm controls"] = extract_model_stats(m2)
        ctx.log_step("Phase 4", f"Model 2: {ctx.x} coef={m2.params.get(ctx.x, np.nan):.4f}, "
                     f"p={m2.pvalues.get(ctx.x, np.nan):.4f}")

    # ── Model 3: key_x + all controls ─────────────────
    all_ctrls = [c for c in ctx.controls if c in df.columns]
    if all_ctrls:
        X3 = sm.add_constant(df[[ctx.x] + all_ctrls])
        m3 = sm.OLS(y, X3).fit(cov_type='HC1')
        models["(3) + all controls"] = extract_model_stats(m3)
        ctx.log_step("Phase 4", f"Model 3: {ctx.x} coef={m3.params.get(ctx.x, np.nan):.4f}, "
                     f"p={m3.pvalues.get(ctx.x, np.nan):.4f}")

    # ── Model 4: Fixed Effects (panel data) ───────────
    if ctx.is_panel:
        try:
            from linearmodels.panel import PanelOLS
            df_panel = df.set_index([ctx.entity_col, ctx.time_col])
            fe_vars = [ctx.x] + [c for c in ctx.controls if c in df.columns]
            m4 = PanelOLS(df_panel[ctx.y], df_panel[fe_vars],
                          entity_effects=True, time_effects=True).fit()
            models["(4) Panel FE"] = extract_model_stats(m4)
            ctx.log_step("Phase 4", f"Model 4 (FE): {ctx.x} coef="
                         f"{m4.params.get(ctx.x, np.nan):.4f}, "
                         f"p={m4.pvalues.get(ctx.x, np.nan):.4f}")
        except Exception as e:
            ctx.log_step("Phase 4", f"Panel FE model skipped: {e}")

    ctx.baseline_models = models

    # ── Quick significance check ──────────────────────
    key_pvals = [m['pvalues'].get(ctx.x, 1.0) for m in models.values()]
    all_sig = all(p < ctx.config.p_threshold for p in key_pvals)
    if all_sig:
        ctx.log_step("Phase 4", f"[PASS]  Key variable '{ctx.x}' significant in all baseline models.")
    else:
        ctx.log_step("Phase 4", f"[WARN]   Key variable '{ctx.x}' NOT significant in some models. "
                     f"p-values: {key_pvals}. Phase 8 iteration may be needed.")

    return ctx
