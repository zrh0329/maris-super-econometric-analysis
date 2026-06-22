"""Phase 10: LLM Review — AI-powered sanity check for empirical results.

The LLM (Claude) reviews all results and flags:
  - Unreasonable coefficient magnitudes
  - Wrong/unexpected signs vs. theory
  - Model specification issues

This is a quality check, NOT p-hacking.
"""

from .context import AnalysisContext
from .utils import significance_stars
import numpy as np


def llm_review(ctx: AnalysisContext) -> AnalysisContext:
    """Execute Phase 10: print structured review report for LLM."""
    ctx.log_step("Phase 10", "Preparing LLM review report...")

    report = _build_review_report(ctx)
    print("\n" + "=" * 60)
    print("  PHASE 10: LLM EMPIRICAL REVIEW")
    print("=" * 60)
    print(report)
    print("=" * 60)
    ctx.review_comments.append("Review report printed.")
    return ctx


def _build_review_report(ctx: AnalysisContext) -> str:
    """Build structured review report."""
    lines = []
    lines.append("## Empirical Results Review")
    lines.append(f"\n- y: {ctx.y}, x: {ctx.x}")
    lines.append(f"- Controls ({len(ctx.controls)}): {ctx.controls}")
    lines.append(f"- Observations: {len(ctx.data) if ctx.data is not None else 'N/A'}")

    if ctx.baseline_models:
        last_key = list(ctx.baseline_models.keys())[-1]
        last_m = ctx.baseline_models[last_key]
        c = last_m['params'].get(ctx.x, np.nan)
        p = last_m['pvalues'].get(ctx.x, np.nan)
        lines.append(f"\n### Baseline: coef={c:.4f}{significance_stars(p)}, p={p:.4f}")
        for lbl, m in ctx.baseline_models.items():
            cc = m['params'].get(ctx.x, np.nan)
            pp = m['pvalues'].get(ctx.x, np.nan)
            lines.append(f"  {lbl}: {cc:.4f}{significance_stars(pp)}")
    if ctx.vif_results:
        lines.append(f"\n### VIF: max={max(ctx.vif_results.values()):.2f}")
    if ctx.mediation_results:
        mr = ctx.mediation_results
        lines.append(f"\n### Mediation: indirect={mr.get('indirect_effect_ab',0):.5f}, "
                     f"Sobel p={mr.get('sobel_pvalue',1):.4f}")
    if ctx.moderation_results:
        mr = ctx.moderation_results
        lines.append(f"\n### Moderation: interaction={mr.get('interaction_coef',0):.4f}, "
                     f"p={mr.get('interaction_pvalue',1):.4f}")
    if ctx.iv_results:
        ir = ctx.iv_results
        lines.append(f"\n### DWH p={ctx.dwh_pvalue:.4f}" if ctx.dwh_pvalue else "\n### DWH: N/A")
        for m in ['2SLS', 'LIML', 'lagged_regression']:
            r = ir.get(m, {})
            if r:
                cc = r.get('iv_coef', r.get('key_x_coef', np.nan))
                pp = r.get('iv_pvalue', r.get('key_x_pvalue', 1.0))
                lines.append(f"  {m}: {cc:.4f}{significance_stars(pp)}")
    if ctx.robustness_results:
        lines.append("\n### Robustness:")
        for n, m in ctx.robustness_results.items():
            cc = m['params'].get(ctx.x, np.nan)
            pp = m['pvalues'].get(ctx.x, np.nan)
            lines.append(f"  {n}: {cc:.4f}{significance_stars(pp)}")

    lines.append("""
### Review Questions
1. Signs consistent with theory?
2. Magnitudes reasonable?
3. Results stable across specs?
4. Any concerns?

Output: markdown with PASS/WARN/FAIL + suggested actions.
""")
    return '\n'.join(lines)
