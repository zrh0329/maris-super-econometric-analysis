"""Phase 0: AI-assisted data preprocessing and column renaming.

Key outputs:
  - 中英文变量对照表 (CN-EN mapping table) as .xlsx
  - Cleaned raw data with English column names as .csv
  - Rename map stored in ctx for traceability
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

from .context import AnalysisContext
from .utils import suggest_concise_name


def auto_preprocess(ctx: AnalysisContext) -> AnalysisContext:
    """Execute Phase 0: auto-detect, auto-clean, auto-rename.

    Steps:
      1. Basic data detection (types, encoding, delimiter).
      2. Generate rename suggestions via LLM prompt (printed for Agent).
      3. Create CN-EN mapping table.
      4. Save cleaned data with English names.
      5. Store mapping in ctx for all downstream phases.
    """
    ctx.log_step("Phase 0", "Starting AI-assisted preprocessing...")

    if ctx.data is None:
        ctx.log_error("Phase 0", "ctx.data is None. Load data first.")
        return ctx

    # Save original data
    ctx.data_original = ctx.data.copy()

    # ── 1. Basic cleaning ─────────────────────────────
    df = ctx.data.copy()

    # Detect and drop fully empty columns
    empty_cols = [c for c in df.columns if df[c].isnull().all() or df[c].nunique() <= 1]
    ctx.dropped_columns = empty_cols  # store for downstream phases
    if empty_cols:
        ctx.log_step("Phase 0", f"Dropped empty/constant columns: {empty_cols}")
        df = df.drop(columns=empty_cols)

    # Strip whitespace from string columns
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str).str.strip()

    # ── 2. Generate rename suggestions ─────────────────
    ctx.log_step("Phase 0", "Generating concise English column names...")
    ctx.log_step("Phase 0", "[HUMAN] Please review the suggested renames and confirm/modify.")

    # Print LLM prompt for Agent to execute
    from .utils import build_rename_prompt
    prompt = build_rename_prompt(df)
    print("\n" + "=" * 60)
    print("  PHASE 0: LLM RENAME PROMPT")
    print("  Pass this to the LLM (Claude) to get concise English names.")
    print("=" * 60)
    print(prompt)
    print("=" * 60)

    # Place rename_map in ctx — Agent will populate it interactively
    ctx.column_rename_map = {}  # Agent fills this
    ctx.column_reverse_map = {}

    # ── 3. Apply renames (if map is populated) ─────────
    if ctx.column_rename_map:
        df = df.rename(columns=ctx.column_rename_map)
        ctx.column_reverse_map = {v: k for k, v in ctx.column_rename_map.items()}
        ctx.log_step("Phase 0", f"Renamed {len(ctx.column_rename_map)} columns.")
    else:
        ctx.log_step("Phase 0", "No rename map yet — using original column names.")
        # Use heuristic fallback for immediate usability
        fallback_map = {}
        for i, col in enumerate(df.columns):
            if any('一' <= c <= '鿿' or '　' <= c <= '〿' for c in col):
                en_name = suggest_concise_name(col, i)
                fallback_map[col] = en_name
        if fallback_map:
            df = df.rename(columns=fallback_map)
            ctx.column_rename_map = fallback_map
            ctx.column_reverse_map = {v: k for k, v in fallback_map.items()}
            ctx.log_step("Phase 0", f"Heuristic fallback renamed {len(fallback_map)} columns.")

    ctx.data = df

    # ── 4. Save CN-EN mapping table (only when actual renames exist) ──
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    ctx.cn_en_table_path = str(ctx.output_dir / 'variable_mapping.xlsx')
    if ctx.column_reverse_map:
        mapping_df = pd.DataFrame([
            {'English_Name': en, 'Original_Name': cn}
            for en, cn in ctx.column_reverse_map.items()
        ])
        mapping_df.to_excel(ctx.cn_en_table_path, index=False)
        ctx.log_step("Phase 0", f"CN-EN mapping saved: {ctx.cn_en_table_path}")
    else:
        ctx.cn_en_table_path = None
        ctx.log_step("Phase 0", "No Chinese column names to map. Skipping mapping table.")

    # ── 5. Save cleaned raw data ──────────────────────
    cleaned_path = ctx.output_dir / 'data_cleaned.csv'
    df.to_csv(cleaned_path, index=False, encoding='utf-8-sig')
    ctx.cleaned_data_path = str(cleaned_path)
    ctx.log_step("Phase 0", f"Cleaned data saved: {cleaned_path}")

    # ── 6. Print data profile for human/LLM review ────
    from .utils import profile_data_for_llm
    profile = profile_data_for_llm(df)
    print("\n" + "=" * 60)
    print("  DATA PROFILE FOR VARIABLE SELECTION")
    print("=" * 60)
    print(profile)
    print("=" * 60)

    return ctx
