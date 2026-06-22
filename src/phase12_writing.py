"""Phase 12: LLM Writing + Comprehensive Adjustment.

The LLM reads all results and writes:
1. Brief Chinese analysis paragraphs for each table section
2. Flags any issues found during review
3. Suggests adjustments if needed (scope: control combos, winsorization, model spec only)

These texts get embedded into the Word document by re-running output_tables_figures.
"""

from .context import AnalysisContext


def llm_writing(ctx: AnalysisContext) -> AnalysisContext:
    """Phase 12: Print structured prompt for LLM to write analysis text.

    The Agent (Claude) should:
    1. Read the review report below
    2. Write 2-4 sentence Chinese analysis paragraphs for each section
    3. Call write_analysis_texts() to embed them into the Word doc
    4. Then re-save the doc
    """
    ctx.log_step("Phase 12", "Preparing LLM writing prompt...")

    prompt = _build_writing_prompt(ctx)
    print("\n" + "=" * 60)
    print("  PHASE 12: LLM WRITING PROMPT")
    print("  Write analysis text for each section.")
    print("=" * 60)
    print(prompt)

    # Store placeholder texts (Agent will fill these via write_analysis_texts)
    ctx.analysis_texts = None

    return ctx


def write_analysis_texts(ctx: AnalysisContext, texts: dict[str, str]) -> AnalysisContext:
    """Store LLM-written analysis texts in ctx and embed into Word doc.

    Args:
        ctx: AnalysisContext
        texts: Dict with keys matching the sections below.
              Each value is a 2-4 sentence Chinese analysis paragraph.

    Keys: desc, vif, baseline, mediation, moderation, heterogeneity,
          endogeneity, robustness
    """
    ctx.analysis_texts = texts
    ctx.log_step("Phase 12", "Analysis texts stored.")

    # Rebuild Word doc with analysis texts embedded
    _rebuild_with_texts(ctx)
    ctx.log_step("Phase 12", "Word doc updated with analysis texts.")
    return ctx


def _rebuild_with_texts(ctx: AnalysisContext) -> None:
    """Rebuild the Word document with LLM-written analysis texts."""
    from .phase9_output import (
        _add_heading, _add_text, _finalize_doc,
        _save_table1_cnen, _save_table2_desc,
        _save_table3_vif, _save_table4_corr,
        _save_table5_baseline,
        _save_table6_mediation, _save_table7_moderation,
        _save_table8_heterogeneity, _save_table9_endogeneity,
        _save_table10_robustness,
        _init_new_doc,
    )

    doc = _init_new_doc(ctx)
    ctx._word_doc = doc
    ctx._word_path = str(ctx.output_dir / 'empirical_results.docx')
    t = ctx.analysis_texts or {}

    _add_heading(doc, "一、变量说明", 2)
    _save_table1_cnen(ctx)
    _add_heading(doc, "二、描述性统计", 2)
    if t.get('desc'): _add_text(doc, t['desc'])
    _save_table2_desc(ctx)

    _add_heading(doc, "三、多重共线性检验", 2)
    if t.get('vif'): _add_text(doc, t['vif'])
    _save_table3_vif(ctx)
    _save_table4_corr(ctx)

    _add_heading(doc, "四、基准回归", 2)
    if t.get('baseline'): _add_text(doc, t['baseline'])
    _save_table5_baseline(ctx)

    _add_heading(doc, "五、机制分析", 2)
    if t.get('mediation'): _add_text(doc, t['mediation'])
    _save_table6_mediation(ctx)
    if t.get('moderation'): _add_text(doc, t['moderation'])
    _save_table7_moderation(ctx)

    _add_heading(doc, "六、异质性分析", 2)
    if t.get('heterogeneity'): _add_text(doc, t['heterogeneity'])
    _save_table8_heterogeneity(ctx, het_var='region')
    _save_table8_heterogeneity(ctx, het_var='policy_pilot')

    _add_heading(doc, "七、内生性处理", 2)
    if t.get('endogeneity'): _add_text(doc, t['endogeneity'])
    _save_table9_endogeneity(ctx)

    _add_heading(doc, "八、稳健性检验", 2)
    if t.get('robustness'): _add_text(doc, t['robustness'])
    _save_table10_robustness(ctx)

    _finalize_doc(ctx)
    ctx.log_step("Phase 12", f"Word doc rebuilt: {ctx._word_path}")


def _build_writing_prompt(ctx: AnalysisContext) -> str:
    """Build a structured prompt for LLM to write analysis text."""
    lines = []
    lines.append("You are an econometrician writing the analysis section of an empirical paper.")
    lines.append("Read the results below and write brief (2-4 sentence) analysis paragraphs.")
    lines.append("")
    lines.append("## Results Summary")
    lines.append(f"  y = {ctx.y}")
    lines.append(f"  x = {ctx.x}")
    lines.append(f"  Controls ({len(ctx.controls)}): {ctx.controls}")
    lines.append(f"  Mediator: {ctx.mediator}")
    lines.append(f"  Moderator: {ctx.moderator}")
    lines.append(f"  IV: {ctx.iv}")
    lines.append(f"  Panel: {ctx.is_panel}")
    lines.append("")

    if ctx.baseline_models:
        lines.append("### Baseline Results")
        for label, m in ctx.baseline_models.items():
            c = m['params'].get(ctx.x, np.nan)
            p = m['pvalues'].get(ctx.x, np.nan)
            from .utils import significance_stars
            lines.append(f"  {label}: coef={c:.4f}{significance_stars(p)}")
        lines.append("")

    if ctx.mediation_results:
        mr = ctx.mediation_results
        lines.append(f"### Mediation")
        lines.append(f"  Total: {mr.get('total_effect_c', 0):.4f}")
        lines.append(f"  Indirect: {mr.get('indirect_effect_ab', 0):.5f}")
        lines.append(f"  Sobel p: {mr.get('sobel_pvalue', 1):.4f}")
        lines.append(f"  Type: {mr.get('mediation_type', 'N/A')}")
        lines.append("")

    if ctx.moderation_results:
        mr = ctx.moderation_results
        lines.append(f"### Moderation")
        lines.append(f"  Interaction: {mr.get('interaction_coef', 0):.4f}")
        lines.append(f"  p: {mr.get('interaction_pvalue', 1):.4f}")
        lines.append("")

    if ctx.iv_results:
        lines.append("### Endogeneity")
        lines.append(f"  DWH p: {ctx.dwh_pvalue:.4f}" if ctx.dwh_pvalue else "  DWH: N/A")
        for m in ['2SLS', 'LIML', 'lagged_regression']:
            r = ctx.iv_results.get(m, {})
            if r:
                c = r.get('iv_coef', r.get('key_x_coef', np.nan))
                p = r.get('iv_pvalue', r.get('key_x_pvalue', 1.0))
                f = r.get('first_stage_f', '')
                from .utils import significance_stars
                lines.append(f"  {m}: {c:.4f}{significance_stars(p)}" + (f" (F={f:.0f})" if f else ""))
        lines.append("")

    if ctx.robustness_results:
        lines.append("### Robustness (kept checks)")
        for n, m in ctx.robustness_results.items():
            c = m['params'].get(ctx.x, np.nan)
            p = m['pvalues'].get(ctx.x, np.nan)
            from .utils import significance_stars
            lines.append(f"  {n}: {c:.4f}{significance_stars(p)}")
        lines.append("")

    lines.append("""
### Instructions

Write ONE paragraph per section (2-4 sentences each). Output format:

```python
{
  "desc": "描述性统计显示...",
  "vif": "VIF检验表明...",
  "baseline": "基准回归结果显示...",
  "mediation": "中介效应检验发现...",
  "moderation": "调节效应分析表明...",
  "heterogeneity": "异质性分析发现...",
  "endogeneity": "内生性处理结果显示...",
  "robustness": "稳健性检验表明..."
}
```

Each paragraph should:
- State the key finding (coefficient, significance)
- Interpret economically (not just statistically)
- Note any caveats (e.g., FE changes sign, weak IV)
- Be concise (2-4 sentences)
- Use Chinese academic language

Return ONLY the Python dict, nothing else.
""")

    return '\n'.join(lines)
