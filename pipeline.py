#!/usr/bin/env python3
"""econometric-analysis pipeline v4.2 — Automated empirical research workflow.

End-to-end: messy data in -> polished Word/Excel report out.
LLM-augmented at key decision points (Phase 0, Phase 2.5, Phase 10, Phase 12).

Usage:
    python pipeline.py --data data.csv --y y --x x --controls c1,c2
    python pipeline.py --example grunfeld --y invest --x value --controls capital
"""

import argparse, sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.context import AnalysisContext
from src.config import AnalysisConfig
from src.phase0_preprocess import auto_preprocess
from src.phase1_clean import clean_and_describe
from src.phase2_select import select_variables
from src.phase3_vif_corr import check_multicollinearity
from src.phase4_baseline import baseline_regression
from src.phase5_mechanism import mechanism_analysis
from src.phase6_endogeneity import endogeneity_treatment
from src.phase7_heterogeneity import heterogeneity_analysis
from src.phase8_robustness import robustness_checks
from src.phase9_output import output_tables_figures, init_output
from src.phase10_review import llm_review
from src.phase11_final_check import final_checklist
from src.phase12_writing import llm_writing


def run_pipeline(ctx: AnalysisContext) -> AnalysisContext:
    """Execute complete econometric analysis pipeline v4.2."""
    print("=" * 60)
    print("  econometric-analysis pipeline v4.2")
    print("  Ordered tables | LLM writing | Final checklist")
    print("=" * 60)

    ctx = init_output(ctx)

    # Phase 0: AI Preprocessing
    ctx = auto_preprocess(ctx)

    # Phase 1: Data Cleaning
    ctx = clean_and_describe(ctx)

    # Phase 2: Variable Selection
    ctx = select_variables(ctx, mode="auto" if not ctx.controls else "manual")

    # Phase 3: VIF + Correlation
    ctx = check_multicollinearity(ctx)
    if not ctx.checkpoint_vif_passed:
        print("\n[CHECKPOINT 1] VIF/Correlation FAILED.")
        print(f"  High pairs: {ctx.high_corr_pairs[:5]}")
        print("  Agent: review and adjust controls, then re-run Phase 3.")

    # Phase 4: Baseline Regression
    ctx = baseline_regression(ctx)

    # Phase 5: Mechanism Analysis
    ctx = mechanism_analysis(ctx)

    # Phase 6: Endogeneity (3 methods)
    ctx = endogeneity_treatment(ctx)

    # Phase 7: Heterogeneity
    ctx = heterogeneity_analysis(ctx)

    # Phase 8: Robustness Checks
    ctx = robustness_checks(ctx)

    # Phase 9: Build Output (Word + Excel + PNG, correct table order)
    ctx = output_tables_figures(ctx)

    # Phase 10: LLM Review
    ctx = llm_review(ctx)

    # Phase 12: LLM Writing + Adjustment
    #   Agent reads results, writes analysis text, updates Word doc
    ctx = llm_writing(ctx)

    # Phase 11: Final Checklist
    ctx = final_checklist(ctx)

    # Summary
    print("\n" + "=" * 60)
    print("  Pipeline complete.")
    print(f"  Word:  {ctx.final_table_docx}")
    print(f"  Excel: {ctx.final_table_xlsx}")
    if ctx.heatmap_path:
        print(f"  Heatmap: {ctx.heatmap_path}")
    if ctx.cn_en_table_path:
        print(f"  CN-EN: {ctx.cn_en_table_path}")
    print(f"  Errors: {len(ctx.errors)}")
    print("=" * 60)
    return ctx


def parse_args():
    p = argparse.ArgumentParser(description="econometric-analysis pipeline v4.2")
    p.add_argument("--data", help="Path to CSV or Excel data file")
    p.add_argument("--example", choices=["grunfeld"], help="Built-in example dataset")
    p.add_argument("--y", default="", help="Dependent variable")
    p.add_argument("--x", default="", help="Key independent variable")
    p.add_argument("--controls", default="", help="Comma-separated controls")
    p.add_argument("--mediator", help="Mediator variable")
    p.add_argument("--moderator", help="Moderator variable")
    p.add_argument("--heterogeneity", help="Heterogeneity var 1")
    p.add_argument("--heterogeneity2", help="Heterogeneity var 2")
    p.add_argument("--heterogeneity3", help="Heterogeneity var 3")
    p.add_argument("--iv", help="Instrumental variable")
    p.add_argument("--candidate-ivs", default="", help="Alternative IVs (comma-sep)")
    p.add_argument("--candidate-mediators", default="", help="Alternative mediators")
    p.add_argument("--candidate-moderators", default="", help="Alternative moderators")
    p.add_argument("--entity", help="Entity ID column (panel)")
    p.add_argument("--time", help="Time column (panel)")
    p.add_argument("--p-threshold", type=float, default=0.05)
    p.add_argument("--vif-threshold", type=float, default=10.0)
    p.add_argument("--output-dir", default="output")
    return p.parse_args()


def main():
    args = parse_args()
    if args.example == "grunfeld":
        import statsmodels.api as sm
        df = sm.datasets.grunfeld.load_pandas().data
        print(f"Loaded Grunfeld: {df.shape[0]} rows")
    elif args.data:
        path = Path(args.data)
        df = pd.read_excel(path) if path.suffix in ('.xlsx', '.xls') else pd.read_csv(path)
        print(f"Loaded {args.data}: {df.shape[0]} rows, {df.shape[1]} cols")
    else:
        sys.exit("Error: --data or --example required.")

    controls = [c.strip() for c in args.controls.split(",") if c.strip()]
    cand_ivs = [c.strip() for c in args.candidate_ivs.split(",") if c.strip()]
    cand_meds = [c.strip() for c in args.candidate_mediators.split(",") if c.strip()]
    cand_mods = [c.strip() for c in args.candidate_moderators.split(",") if c.strip()]

    het_vars = []
    for h in [args.heterogeneity, args.heterogeneity2, args.heterogeneity3]:
        if h: het_vars.append(h)

    config = AnalysisConfig(
        p_threshold=args.p_threshold, vif_threshold=args.vif_threshold,
        output_dir=args.output_dir,
        candidate_ivs=cand_ivs, candidate_mediators=cand_meds,
        candidate_moderators=cand_mods, heterogeneity_vars=het_vars,
        auto_iterate_mechanism=True, auto_iterate_iv=True,
    )

    ctx = AnalysisContext(data=df, y=args.y, x=args.x, controls=controls,
        mediator=args.mediator, moderator=args.moderator,
        heterogeneity_vars=het_vars, iv=args.iv,
        entity_col=args.entity, time_col=args.time, config=config)
    run_pipeline(ctx)


if __name__ == "__main__":
    main()
