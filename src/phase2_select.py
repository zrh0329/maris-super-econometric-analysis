"""Phase 2 + Phase 2.5: Variable selection workflow with LLM guidance.

Phase 2: Interactive variable selection — asks user/LLM for y/x/controls.
Phase 2.5: LLM-driven variable recommendation based on data profile.

v4.0: Full LLM integration. Agent-driven selection flow.
"""

from typing import Optional
import pandas as pd
import numpy as np
import statsmodels.api as sm

from .context import AnalysisContext
from .utils import extract_model_stats, entropy_weight_index


def select_variables(ctx: AnalysisContext, mode: str = "auto",
                     candidate_controls: Optional[list[str]] = None,
                     entropy_cols: Optional[list[str]] = None) -> AnalysisContext:
    """Execute Phase 2: variable selection.

    If y/x are already set, validates them.
    If controls are empty, runs automatic screening.
    Always runs AI candidate recommendation for mediation/moderation/IV.
    """
    ctx.log_step("Phase 2", f"Variable selection mode: {mode}")

    if ctx.data is None:
        ctx.log_error("Phase 2", "ctx.data is None.")
        return ctx

    df = ctx.data

    # If y/x not set → print LLM prompt and return (Agent handles interactively)
    if not ctx.y or not ctx.x or ctx.y not in df.columns or ctx.x not in df.columns:
        _print_llm_selection_prompt(ctx)
        return ctx

    # Validate y and x
    for var, role in [(ctx.y, "dependent"), (ctx.x, "key independent")]:
        if var not in df.columns:
            ctx.log_error("Phase 2", f"{role} variable '{var}' not found.")
            return ctx

    # Entropy composite (optional)
    if entropy_cols:
        valid = [c for c in entropy_cols if c in df.columns]
        if len(valid) >= 2:
            composite = entropy_weight_index(df, valid)
            name = f"entropy_{'_'.join(valid[:2])}"
            df[name] = composite
            ctx.controls.append(name)
            ctx.log_step("Phase 2", f"Entropy index '{name}' added.")

    # Auto-select controls if empty
    if mode == "auto" and not ctx.controls:
        ctx = _auto_screen_controls(ctx, df, candidate_controls)

    # AI recommendation (always runs)
    ctx = _recommend_candidates(ctx, df)

    # Validate
    all_needed = [ctx.y, ctx.x] + ctx.controls
    missing = [v for v in all_needed if v not in df.columns]
    if missing:
        ctx.log_error("Phase 2", f"Variables missing: {missing}")

    ctx.data = df
    ctx.log_step("Phase 2", f"Variables: y='{ctx.y}', x='{ctx.x}', "
                 f"controls={len(ctx.controls)}, mediator='{ctx.mediator}', "
                 f"moderator='{ctx.moderator}', iv='{ctx.iv}'")
    return ctx


def set_variables_from_llm(ctx: AnalysisContext,
                           y: str = "", x: str = "",
                           controls: Optional[list[str]] = None,
                           mediator: str = "", moderator: str = "",
                           iv: str = "",
                           heterogeneity_vars: Optional[list[str]] = None) -> AnalysisContext:
    """Set variables after LLM selection. Called by the Agent."""
    if y: ctx.y = y
    if x: ctx.x = x
    if controls is not None: ctx.controls = controls
    if mediator: ctx.mediator = mediator
    if moderator: ctx.moderator = moderator
    if iv: ctx.iv = iv
    if heterogeneity_vars is not None: ctx.heterogeneity_vars = heterogeneity_vars
    ctx.log_step("Phase 2.5", f"LLM set: y='{ctx.y}', x='{ctx.x}', "
                 f"controls={ctx.controls}, mediator={ctx.mediator}, "
                 f"moderator={ctx.moderator}, iv={ctx.iv}")
    return ctx


def _auto_screen_controls(ctx, df, candidates=None) -> AnalysisContext:
    """Data-driven control selection via univariate screening (p < 0.25)."""
    exclude = [ctx.y, ctx.x, ctx.entity_col, ctx.time_col,
               ctx.mediator, ctx.moderator, ctx.heterogeneity_var, ctx.iv]
    exclude = [e for e in exclude if e is not None]
    if candidates is None:
        candidates = [c for c in df.select_dtypes(include=[np.number]).columns
                      if c not in exclude]
    selected = []
    for ctrl in candidates:
        try:
            sub = df[[ctx.y, ctx.x, ctrl]].dropna()
            if len(sub) < 30: continue
            X = sm.add_constant(sub[[ctx.x, ctrl]])
            m = sm.OLS(sub[ctx.y], X).fit()
            if ctrl in m.pvalues and m.pvalues[ctrl] < 0.25:
                selected.append(ctrl)
        except:
            continue
    ctx.controls = selected
    ctx.log_step("Phase 2", f"Auto-screened {len(selected)} controls.")
    return ctx


def _recommend_candidates(ctx: AnalysisContext, df: pd.DataFrame) -> AnalysisContext:
    """AI-driven candidate recommendation based on correlation patterns."""
    ctx.log_step("Phase 2", "--- AI Candidate Recommendation ---")
    y, x = ctx.y, ctx.x
    exclude = [y, x] + ctx.controls + [ctx.entity_col, ctx.time_col,
               ctx.mediator, ctx.moderator, ctx.heterogeneity_var, ctx.iv]
    exclude = [e for e in exclude if e is not None]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    pool = [c for c in numeric_cols if c not in exclude]
    if len(pool) < 3:
        return ctx

    corr_y = df[pool + [y]].corr()[y].drop(y).abs()
    corr_x = df[pool + [x]].corr()[x].drop(x).abs()

    # Mediators: corr with BOTH X and Y
    med_scores = {}
    for v in pool:
        ry = corr_y.get(v, 0); rx = corr_x.get(v, 0)
        if ry > 0.05 and rx > 0.05:
            med_scores[v] = ry * rx
    ctx.recommended_mediators = sorted(med_scores, key=med_scores.get, reverse=True)[:5]

    # Moderators: corr with Y, low corr with X
    mod_scores = {}
    for v in pool:
        ry = corr_y.get(v, 0); rx = corr_x.get(v, 0)
        if ry > 0.03 and rx < 0.3:
            mod_scores[v] = ry / (rx + 0.01)
    ctx.recommended_moderators = sorted(mod_scores, key=mod_scores.get, reverse=True)[:5]

    # IVs: corr with X, NOT with Y
    iv_scores = {}
    for v in pool:
        ry = corr_y.get(v, 0); rx = corr_x.get(v, 0)
        if rx > 0.05 and ry < 0.05:
            iv_scores[v] = rx / (ry + 0.001)
    ctx.recommended_ivs = sorted(iv_scores, key=iv_scores.get, reverse=True)[:5]

    # Heterogeneity: low-cardinality variables
    het_candidates = []
    for v in df.columns:
        if v in exclude: continue
        n = df[v].dropna().nunique()
        if 2 <= n <= 5 or (n <= 10 and df[v].dtype in ['int64', 'object']):
            het_candidates.append(v)
    ctx.recommended_heterogeneity = het_candidates[:5]

    print("\n  ====== AI CANDIDATE RECOMMENDATIONS ======")
    print(f"  Mediators:     {ctx.recommended_mediators[:3]}")
    print(f"  Moderators:    {ctx.recommended_moderators[:3]}")
    print(f"  IVs:           {ctx.recommended_ivs[:3]}")
    print(f"  Heterogeneity: {ctx.recommended_heterogeneity[:3]}")
    print("  ==========================================\n")
    return ctx


def _print_llm_selection_prompt(ctx: AnalysisContext) -> None:
    """Print structured prompt for LLM variable selection."""
    df = ctx.data
    print("\n" + "=" * 60)
    print("  PHASE 2.5: LLM VARIABLE SELECTION")
    print("  y/x not set. Review data profile and recommend.")
    print("=" * 60)
    for col in df.columns:
        try:
            is_num = np.issubdtype(df[col].dtype, np.number)
        except TypeError:
            is_num = False
        if not is_num:
            continue
        desc = df[col].describe()
        n_miss = int(df[col].isnull().sum())
        print(f"  {col}: mean={desc['mean']:.3f}, sd={desc['std']:.3f}, "
              f"min={desc['min']:.3f}, max={desc['max']:.3f}, miss={n_miss}")
    print("\nRecommend: y=, x=, controls=[...], mediator=, moderator=, iv=, het=[]")
    print("=" * 60)
