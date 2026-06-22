#!/usr/bin/env python3
"""Example usage patterns for econometric-analysis pipeline.

These patterns show how an Agent (Claude Code) can invoke the pipeline
programmatically -- inspecting intermediate state, handling checkpoint
failures, and customizing each phase.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from src.context import AnalysisContext
from src.config import AnalysisConfig
from pipeline import run_pipeline


# ═══════════════════════════════════════════════════════
# Example 1: Minimal usage -- Agent provides data + vars
# ═══════════════════════════════════════════════════════

def example_minimal():
    """Agent loads data, specifies y and x, lets pipeline auto-select controls."""
    # Simulate some data
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame({
        'profit': rng.normal(10, 3, n),
        'rd_spending': rng.normal(2, 0.5, n),
        'firm_size': rng.lognormal(5, 1, n),
        'leverage': rng.beta(2, 5, n),
        'firm_age': rng.integers(1, 30, n),
        'market_share': rng.beta(2, 10, n),
    })
    # Make rd_spending affect profit
    df['profit'] += 1.5 * df['rd_spending'] + 0.3 * df['firm_size'] + rng.normal(0, 0.5, n)

    ctx = AnalysisContext(data=df, y='profit', x='rd_spending')
    ctx = run_pipeline(ctx)

    print("\n=== Example 1: Minimal ===")
    print(f"Summary: {ctx.summary}")
    return ctx


# ═══════════════════════════════════════════════════════
# Example 2: Full specification with all variable roles
# ═══════════════════════════════════════════════════════

def example_full():
    """Agent specifies all variable roles explicitly."""
    rng = np.random.default_rng(42)
    n = 800
    df = pd.DataFrame({
        'performance': rng.normal(50, 10, n),
        'digital_level': rng.normal(3, 1, n),
        'firm_size': rng.lognormal(5, 1, n),
        'leverage': rng.beta(2, 5, n),
        'firm_age': rng.integers(1, 30, n),
        'innovation': rng.normal(2, 0.8, n),
        'market_competition': rng.beta(3, 3, n),
        'region': rng.integers(0, 3, n),
        'broadband_distance': rng.exponential(10, n),
        'year': np.repeat(range(2015, 2025), 80),
        'firm_id': np.tile(range(80), 10),
    })
    df['innovation'] += 0.7 * df['digital_level'] + rng.normal(0, 0.3, n)
    df['performance'] += (2.0 * df['digital_level'] + 0.4 * df['innovation']
                          + 0.2 * df['firm_size'] + rng.normal(0, 2, n))

    config = AnalysisConfig(p_threshold=0.05, output_dir="output_full")

    ctx = AnalysisContext(
        data=df,
        y='performance',
        x='digital_level',
        controls=['firm_size', 'leverage', 'firm_age'],
        mediator='innovation',
        moderator='market_competition',
        heterogeneity_var='region',
        iv='broadband_distance',
        entity_col='firm_id',
        time_col='year',
        config=config,
    )
    ctx = run_pipeline(ctx)

    print("\n=== Example 2: Full ===")
    print(f"Summary: {ctx.summary}")
    if ctx.mediation_results:
        print(f"Mediation: indirect={ctx.mediation_results.get('indirect_effect_ab', 'N/A')}")
    return ctx


# ═══════════════════════════════════════════════════════
# Example 3: Agent inspects and retries after checkpoint failure
# ═══════════════════════════════════════════════════════

def example_checkpoint_retry():
    """Agent detects VIF failure, removes problematic variable, retries."""
    rng = np.random.default_rng(42)
    n = 200

    # Create highly collinear variables
    x1 = rng.normal(0, 1, n)
    x2 = x1 + rng.normal(0, 0.05, n)  # nearly identical to x1

    df = pd.DataFrame({
        'y': 1 + 2*x1 + rng.normal(0, 0.5, n),
        'key_x': x1,
        'control_a': x2,          # collinear with key_x
        'control_b': rng.normal(0, 1, n),
        'control_c': rng.normal(0, 1, n),
    })

    from src.phase3_vif_corr import check_multicollinearity
    from src.phase2_select import select_variables
    from src.phase4_baseline import baseline_regression

    ctx = AnalysisContext(data=df, y='y', x='key_x',
                          controls=['control_a', 'control_b', 'control_c'])

    # Phase 3: will likely fail because control_a ≈ key_x
    ctx = check_multicollinearity(ctx)
    print(f"\n=== Example 3: Checkpoint Retry ===")
    print(f"VIF passed: {ctx.checkpoint_vif_passed}")
    print(f"VIF results: {ctx.vif_results}")
    print(f"High corr pairs: {ctx.high_corr_pairs}")

    if not ctx.checkpoint_vif_passed:
        # Agent removes the problematic variable
        print("Agent action: removing 'control_a' (collinear with key_x)")
        ctx.controls = ['control_b', 'control_c']
        ctx = check_multicollinearity(ctx)
        print(f"After fix -- VIF passed: {ctx.checkpoint_vif_passed}")

    return ctx


# ═══════════════════════════════════════════════════════
# Example 4: Grunfeld dataset (real econometric data)
# ═══════════════════════════════════════════════════════

def example_grunfeld():
    """Run pipeline on the classic Grunfeld (1958) investment dataset."""
    import statsmodels.api as sm

    grunfeld = sm.datasets.grunfeld.load_pandas().data
    ctx = AnalysisContext(
        data=grunfeld,
        y='invest',
        x='value',
        controls=['capital'],
        entity_col='firm',
        time_col='year',
    )
    ctx = run_pipeline(ctx)

    print("\n=== Example 4: Grunfeld ===")
    print(f"Summary: {ctx.summary}")
    if ctx.baseline_models:
        for label, m in ctx.baseline_models.items():
            print(f"  {label}: {ctx.x} coef={m['params'].get(ctx.x, 'N/A')}")
    return ctx


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "grunfeld":
        example_grunfeld()
    elif len(sys.argv) > 1 and sys.argv[1] == "checkpoint":
        example_checkpoint_retry()
    else:
        print("Running all examples...\n")
        example_grunfeld()
