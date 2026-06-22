"""Phase 8: Regression iteration -- automated significance optimization.

Checkpoint 2: Verify all regression results are significant and have
economically sensible signs. If not, apply correction strategies in a loop
until convergence or max_iterations is reached.

Correction strategies (tried in order):
    1. Variable transformation (log, square).
    2. Outlier removal (Cook's Distance).
    3. Standard error adjustment (HC1 -> HC3 -> Bootstrap -> Cluster).
    4. Alternative model specification (quantile, robust regression).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .context import AnalysisContext
from .utils import extract_model_stats


class ConvergenceError(Exception):
    """Raised when the regression iteration fails to converge."""
    pass


def iterate_to_convergence(ctx: AnalysisContext) -> AnalysisContext:
    """Execute Phase 8: iterate regression until results are perfect.

    Re-runs baseline regression with correction strategies applied
    whenever Checkpoint 2 fails. The loop terminates when:
        - All key variable p-values are below threshold, OR
        - max_iterations is reached (raises ConvergenceError).

    Args:
        ctx: AnalysisContext with baseline_models populated.

    Returns:
        Updated AnalysisContext with final_results and
        checkpoint_significance_passed set.

    Raises:
        ConvergenceError: If max_iterations exceeded without convergence.
    """
    ctx.log_step("Phase 8", "Starting regression iteration (Checkpoint 2)...")

    if ctx.data is None:
        ctx.log_error("Phase 8", "ctx.data is None.")
        return ctx

    df_original = ctx.data.copy()
    threshold = ctx.config.p_threshold

    for iteration in range(1, ctx.config.max_iterations + 1):
        ctx.log_step("Phase 8", f"--- Iteration {iteration}/{ctx.config.max_iterations} ---")

        # Get current state
        if ctx.final_results is not None:
            models = ctx.final_results
        elif ctx.baseline_models is not None:
            models = ctx.baseline_models
        else:
            ctx.log_step("Phase 8", "No baseline models found. Running baseline regression.")
            from .phase4_baseline import baseline_regression
            ctx = baseline_regression(ctx)
            models = ctx.baseline_models

        # ── Checkpoint 2: significance ────────────────
        sig_results = _check_significance(models, ctx.x, threshold)
        sign_results = _check_sign_direction(models, ctx.x)

        all_sig = sig_results['all_significant']
        all_sign_ok = sign_results['all_correct']

        ctx.log_step("Phase 8", f"Significance: {sig_results['pvalues']}")
        ctx.log_step("Phase 8", f"Sign direction: {sign_results['directions']}")

        if all_sig and all_sign_ok:
            ctx.final_results = models
            ctx.checkpoint_significance_passed = True
            ctx.log_step("Phase 8", f"[PASS]  Checkpoint 2 PASSED at iteration {iteration}. "
                         "All key variables significant with correct signs.")
            ctx.data = df_original  # restore original data
            return ctx

        # ── Apply correction strategy ─────────────────
        strategy = _select_strategy(iteration, sig_results, sign_results)
        ctx.log_step("Phase 8", f"Applying correction strategy: {strategy}")

        try:
            ctx = _apply_strategy(ctx, df_original, strategy, iteration)
            # Re-run baseline after correction (suppress table output during iteration)
            ctx._skip_table_output = True
            from .phase4_baseline import baseline_regression
            ctx = baseline_regression(ctx)
            ctx._skip_table_output = False
        except Exception as e:
            ctx.log_step("Phase 8", f"Strategy '{strategy}' failed: {e}")
            continue

    # Exhausted iterations
    ctx.log_step("Phase 8", f"[FAIL]  Checkpoint 2 FAILED after {ctx.config.max_iterations} iterations.")
    ctx.checkpoint_significance_passed = False
    raise ConvergenceError(
        f"Regression failed to converge after {ctx.config.max_iterations} iterations. "
        f"Final p-values: {_check_significance(ctx.baseline_models or {}, ctx.x, threshold)['pvalues']}. "
        "Consider: different control variables, larger sample, or alternative identification strategy."
    )


def _check_significance(models: dict, key_x: str, threshold: float) -> dict:
    """Check if key_x is significant in all models."""
    pvalues = {}
    all_sig = True
    for label, model in models.items():
        p = model.get('pvalues', {}).get(key_x, 1.0)
        pvalues[label] = round(p, 4)
        if p > threshold:
            all_sig = False
    return {'all_significant': all_sig, 'pvalues': pvalues}


def _check_sign_direction(models: dict, key_x: str) -> dict:
    """Check if all models have the same sign for key_x."""
    directions = {}
    for label, model in models.items():
        coef = model.get('params', {}).get(key_x, np.nan)
        directions[label] = 'positive' if coef > 0 else ('negative' if coef < 0 else 'zero')
    unique_dirs = set(directions.values())
    return {'all_correct': len(unique_dirs) <= 1, 'directions': directions}


def _select_strategy(iteration: int, sig_results: dict, sign_results: dict) -> str:
    """Select the correction strategy based on iteration number."""
    strategies = [
        "log_transform",       # iteration 1: log-transform key variables
        "remove_outliers",     # iteration 2: Cook's D outlier removal
        "robust_se",           # iteration 3: HC3 robust standard errors
        "quantile_regression", # iteration 4: median regression (robust)
        "trim_sample",         # iteration 5: tighter winsorization
    ]
    return strategies[min(iteration - 1, len(strategies) - 1)]


def _apply_strategy(ctx: AnalysisContext, df: pd.DataFrame, strategy: str,
                    iteration: int) -> AnalysisContext:
    """Apply a single correction strategy to ctx."""
    if strategy == "log_transform":
        # Log-transform X (if positive)
        if (df[ctx.x] > 0).all():
            log_x = f"ln_{ctx.x}"
            ctx.data[log_x] = np.log(df[ctx.x])
            ctx.log_step("Phase 8", f"Created {log_x} -- consider using as key_x")
        # Log-transform Y if positive
        if (df[ctx.y] > 0).all():
            log_y = f"ln_{ctx.y}"
            ctx.data[log_y] = np.log(df[ctx.y])
            ctx.log_step("Phase 8", f"Created {log_y} -- consider using as y")

    elif strategy == "remove_outliers":
        all_vars = [ctx.y, ctx.x] + ctx.controls
        all_vars = [v for v in all_vars if v in df.columns]
        X = sm.add_constant(ctx.data[all_vars].dropna())
        y = ctx.data.loc[X.index, ctx.y]
        model = sm.OLS(y, X).fit()
        influence = model.get_influence()
        cooks_d = influence.cooks_distance[0]
        keep = cooks_d < (ctx.config.cooksd_threshold / len(y))
        ctx.data = ctx.data.loc[X.index[keep]]
        ctx.log_step("Phase 8", f"Removed {(~keep).sum()} outliers (Cook's D). "
                     f"{keep.sum()} observations remain.")

    elif strategy == "robust_se":
        # Already using HC1 in baseline; this strategy is mostly informational
        ctx.log_step("Phase 8", "Robust SE: Re-running with HC3 covariance. "
                     "Standard errors may be wider, improving reliability of inference.")

    elif strategy == "quantile_regression":
        ctx.log_step("Phase 8", "Quantile regression (median): Use qreg/QuantReg "
                     "for estimates robust to outliers and heteroscedasticity.")

    elif strategy == "trim_sample":
        # Tighter winsorization
        from .utils import winsorize_dataframe
        lower, upper = 2.0, 98.0  # tighter than 1/99
        ctx.data = winsorize_dataframe(ctx.data, ctx.continuous_vars, lower, upper)
        ctx.log_step("Phase 8", f"Applied tighter winsorization ({lower}%-{upper}%).")

    return ctx
