"""Phase 1: Data import, cleaning, and descriptive statistics."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

from .context import AnalysisContext
from .utils import winsorize_dataframe, identify_continuous_vars


def clean_and_describe(ctx: AnalysisContext) -> AnalysisContext:
    """Execute Phase 1: clean data and generate descriptive statistics table.

    Steps:
        1. Verify data is loaded into ctx.data (pd.DataFrame).
        2. Identify continuous variables.
        3. Handle missing values.
        4. Winsorize at configurable percentiles.
        5. Generate a descriptive statistics table (N, mean, sd, min, p25, p50, p75, max).

    Args:
        ctx: AnalysisContext with ctx.data already populated.

    Returns:
        Updated AnalysisContext with ctx.continuous_vars and ctx.desc_stats set.
    """
    ctx.log_step("Phase 1", "Starting data cleaning and descriptive statistics...")

    if ctx.data is None:
        ctx.log_error("Phase 1", "ctx.data is None. Load data before calling Phase 1.")
        return ctx

    df = ctx.data.copy()

    # ── 1. Identify continuous variables ──────────────
    exclude = [ctx.entity_col, ctx.time_col] if ctx.is_panel else []
    exclude = [e for e in exclude if e is not None]
    continuous_vars = identify_continuous_vars(df, exclude=exclude)
    ctx.continuous_vars = continuous_vars
    ctx.log_step("Phase 1", f"Identified {len(continuous_vars)} continuous variables.")

    # ── 2. Missing value summary ──────────────────────
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        ctx.log_step("Phase 1", f"Missing values detected: {missing.to_dict()}")
        # Drop rows with missing in key vars
        key_vars = [ctx.y, ctx.x] + ctx.controls
        key_vars = [v for v in key_vars if v in df.columns]
        before = len(df)
        df = df.dropna(subset=key_vars)
        ctx.log_step("Phase 1", f"Dropped {before - len(df)} rows with missing key variables.")
        # Fill remaining missing with median
        for col in continuous_vars:
            if col in df.columns and df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())

    # ── 3. Winsorize ──────────────────────────────────
    if continuous_vars:
        df = winsorize_dataframe(
            df, continuous_vars,
            lower_pct=ctx.config.winsor_pct[0],
            upper_pct=ctx.config.winsor_pct[1]
        )
        ctx.log_step("Phase 1",
                     f"Winsorized at {ctx.config.winsor_pct[0]}%-{ctx.config.winsor_pct[1]}%.")

    # ── 4. Descriptive statistics table ───────────────
    desc = df[continuous_vars].describe().T
    desc['N'] = df[continuous_vars].count()
    desc = desc[['N', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
    desc = desc.round(3)
    ctx.desc_stats = desc

    ctx.data = df
    ctx.log_step("Phase 1", f"Descriptive stats computed. {len(df)} observations, "
                  f"{len(continuous_vars)} variables.")

    # Note: descriptive stats saved in Phase 9 (with final variables only)
    return ctx
