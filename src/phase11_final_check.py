"""Phase 11: Final Automated Checklist — validate 10-table output completeness.

Checks:
  1. 中英文变量对照表 (CN-EN mapping)
  2. 描述性统计 (Descriptive stats)
  3. VIF检验 (VIF multicollinearity)
  4. 相关性分析 (Correlation matrix)
  5. 基准回归 (Baseline regression)
  6. 中介效应 (Mediation)
  7. 调节效应 (Moderation)
  8. 异质性分析 (Heterogeneity)
  9. 内生性处理 (Endogeneity)
  10. 稳健性检验 (Robustness)
  11. Word文档已生成
  12. 除对照表外无中文变量名
  13. 核心变量显著
  14. 无不合理符号/量级
"""

from .context import AnalysisContext
from .utils import significance_stars
import numpy as np


def final_checklist(ctx: AnalysisContext) -> AnalysisContext:
    """Phase 11: run automated final checklist and print report."""
    ctx.log_step("Phase 11", "Running final checklist...")

    checklist = {}
    issues = []

    # 1: CN-EN mapping (optional — skipped when all columns already English)
    checklist['1. CN-EN Mapping Table'] = ctx.cn_en_table_path is not None
    checklist['2. Descriptive Statistics'] = ctx.desc_stats is not None
    checklist['3. VIF Table'] = ctx.vif_results is not None and len(ctx.vif_results) > 0
    checklist['4. Correlation Matrix'] = ctx.corr_matrix is not None
    has_base = ctx.baseline_models is not None and len(ctx.baseline_models) > 0
    checklist['5. Baseline Regression'] = has_base
    checklist['6. Mediation'] = ctx.mediation_results is not None
    checklist['7. Moderation'] = ctx.moderation_results is not None
    checklist['8. Heterogeneity'] = ctx.heterogeneity_results is not None
    checklist['9. Endogeneity'] = ctx.iv_results is not None
    checklist['10. Robustness'] = ctx.robustness_results is not None
    checklist['11. Word Output'] = ctx.final_table_docx is not None

    # 12: Chinese variable names check
    if ctx.data is not None:
        cn_cols = [c for c in ctx.data.columns if any('一' <= ch <= '鿿' for ch in str(c))]
        checklist['12. No Chinese Var Names (excl mapping)'] = len(cn_cols) == 0
        if cn_cols: issues.append(f"Chinese cols: {cn_cols}")
    else:
        checklist['12. No Chinese Var Names'] = False

    # 13: Key variable significant
    if has_base:
        last_m = ctx.baseline_models[list(ctx.baseline_models.keys())[-1]]
        pval = last_m['pvalues'].get(ctx.x, 1.0)
        sig = pval < 0.05
        checklist['13. Key Var Significant'] = sig
        if not sig: issues.append(f"Key var '{ctx.x}' not sig (p={pval:.4f})")
    else:
        checklist['13. Key Var Significant'] = False

    # 14: Reasonable magnitude
    if has_base:
        last_m = ctx.baseline_models[list(ctx.baseline_models.keys())[-1]]
        coef = last_m['params'].get(ctx.x, np.nan)
        if not np.isnan(coef) and abs(coef) > 10:
            issues.append(f"Coefficient {coef:.2f} unusually large")
        checklist['14. Reasonable Magnitude'] = not (not np.isnan(coef) and abs(coef) > 10)
    else:
        checklist['14. Reasonable Magnitude'] = False

    n_pass = sum(1 for v in checklist.values() if v)
    n_total = len(checklist)
    longest = max(len(k) for k in checklist)

    report = []
    report.append("=" * 60)
    report.append("  PHASE 11: FINAL CHECKLIST")
    report.append(f"  {n_pass}/{n_total} passed")
    report.append("=" * 60)
    for k, v in checklist.items():
        note = ""
        if k == '1. CN-EN Mapping Table' and not v:
            note = " (N/A — no Chinese cols)"
        report.append(f"  {'PASS' if v else 'FAIL'}  {k}{note}")
    if issues:
        report.append("")
        for iss in issues:
            report.append(f"  WARN: {iss}")
    if n_pass == n_total:
        report.append("\n  ALL CHECKS PASSED!")
    report.append("=" * 60)

    report_str = '\n'.join(report)
    print(report_str)
    ctx.final_checklist = checklist
    ctx.final_checklist_report = report_str
    return ctx
