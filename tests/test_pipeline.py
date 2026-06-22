"""End-to-end tests for econometric-analysis pipeline.

Uses statsmodels' built-in Grunfeld dataset for reliable CI testing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
import numpy as np

from src.config import AnalysisConfig
from src.context import AnalysisContext
from src.utils import winsorize_series, center_variable, entropy_weight_index
from src.phase1_clean import clean_and_describe
from src.phase2_select import select_variables
from src.phase3_vif_corr import check_multicollinearity
from src.phase4_baseline import baseline_regression
from src.phase5_mechanism import mechanism_analysis
from src.phase6_endogeneity import endogeneity_treatment
from src.phase7_heterogeneity import heterogeneity_analysis
from src.phase8_iterate import iterate_to_convergence, ConvergenceError
from src.phase9_output import output_tables_figures


# ── Fixtures ──────────────────────────────────────────

@pytest.fixture
def grunfeld_df():
    """Load the classic Grunfeld investment dataset."""
    import statsmodels.api as sm
    return sm.datasets.grunfeld.load_pandas().data


@pytest.fixture
def ctx_grunfeld(grunfeld_df):
    """Create a basic AnalysisContext with Grunfeld data."""
    return AnalysisContext(
        data=grunfeld_df,
        y='invest',
        x='value',
        controls=['capital'],
        entity_col='firm',
        time_col='year',
    )


@pytest.fixture
def ctx_synthetic():
    """Create a synthetic dataset with known properties."""
    rng = np.random.default_rng(42)
    n = 300
    x = rng.normal(2, 0.5, n)
    m = 0.6 * x + rng.normal(0, 0.3, n)  # mediator
    w = rng.normal(0, 1, n)              # moderator
    y = 1.0 + 1.5 * x + 0.4 * m + 0.3 * w + 0.2 * x * w + rng.normal(0, 0.5, n)
    control = rng.lognormal(2, 1, n)

    df = pd.DataFrame({
        'y': y, 'x': x, 'm': m, 'w': w, 'control': control,
    })

    return AnalysisContext(
        data=df, y='y', x='x', controls=['control'],
        mediator='m', moderator='w',
    )


# ── Unit tests: utils ─────────────────────────────────

class TestUtils:
    def test_winsorize(self):
        s = pd.Series([1, 2, 3, 4, 5, 100])
        result = winsorize_series(s, lower_pct=10, upper_pct=90)
        assert result.max() < 100
        assert result.min() > 1

    def test_center(self):
        s = pd.Series([1, 2, 3, 4, 5])
        centered = center_variable(s)
        assert abs(centered.mean()) < 1e-10

    def test_entropy_weight(self):
        rng = np.random.default_rng(42)
        df = pd.DataFrame({
            'a': rng.normal(0, 1, 100),
            'b': rng.normal(0, 2, 100),  # more dispersed -> higher weight
            'c': rng.normal(0, 0.5, 100),
        })
        result = entropy_weight_index(df, ['a', 'b', 'c'])
        assert len(result) == 100
        assert result.min() >= 0
        assert result.max() <= 1


# ── Integration tests: each phase ─────────────────────

class TestPhase1:
    def test_clean_grunfeld(self, ctx_grunfeld):
        ctx = clean_and_describe(ctx_grunfeld)
        assert ctx.desc_stats is not None
        assert len(ctx.continuous_vars) >= 3
        assert 'invest' in ctx.continuous_vars


class TestPhase2:
    def test_select_manual(self, ctx_grunfeld):
        ctx = clean_and_describe(ctx_grunfeld)
        ctx = select_variables(ctx, mode="manual")
        assert ctx.x in ctx.data.columns
        assert ctx.y in ctx.data.columns

    def test_select_with_entropy(self, ctx_grunfeld):
        ctx = clean_and_describe(ctx_grunfeld)
        ctx.controls = []
        ctx = select_variables(ctx, mode="manual",
                               entropy_cols=['capital', 'value'])
        # should have added entropy composite to controls
        assert any('entropy' in c for c in ctx.controls)


class TestPhase3:
    def test_vif_grunfeld(self, ctx_grunfeld):
        ctx = clean_and_describe(ctx_grunfeld)
        ctx = check_multicollinearity(ctx)
        assert ctx.vif_results is not None
        assert ctx.corr_matrix is not None
        # value and capital are correlated; VIF should be computed
        assert 'value' in ctx.vif_results


class TestPhase4:
    def test_baseline_grunfeld(self, ctx_grunfeld):
        ctx = clean_and_describe(ctx_grunfeld)
        ctx = baseline_regression(ctx)
        assert ctx.baseline_models is not None
        assert len(ctx.baseline_models) >= 3
        # value should be significant predictor of invest
        for label, m in ctx.baseline_models.items():
            p = m['pvalues'].get('value', 1.0)
            assert p < 0.05, f"{label}: value p={p}"


class TestPhase5:
    def test_mediation_synthetic(self, ctx_synthetic):
        ctx = clean_and_describe(ctx_synthetic)
        ctx = mechanism_analysis(ctx)
        assert ctx.mediation_results is not None
        # indirect effect should be positive (m = 0.6*x + noise)
        assert ctx.mediation_results['indirect_effect_ab'] > 0
        assert ctx.mediation_results['sobel_z'] > 1.0

    def test_moderation_synthetic(self, ctx_synthetic):
        ctx = clean_and_describe(ctx_synthetic)
        ctx = mechanism_analysis(ctx)
        assert ctx.moderation_results is not None
        # interaction term should be significant
        assert ctx.moderation_results['interaction_significant'] is True


class TestPhase6:
    def test_no_iv_skips_gracefully(self, ctx_grunfeld):
        ctx = clean_and_describe(ctx_grunfeld)
        ctx = endogeneity_treatment(ctx)
        # Should not crash even without IV
        assert ctx.iv_results is not None


class TestPhase7:
    def test_no_het_skips_gracefully(self, ctx_grunfeld):
        ctx = clean_and_describe(ctx_grunfeld)
        ctx = heterogeneity_analysis(ctx)
        assert ctx.heterogeneity_results is not None


class TestPhase8:
    def test_converges_on_synthetic(self, ctx_synthetic):
        ctx = clean_and_describe(ctx_synthetic)
        ctx = baseline_regression(ctx)
        ctx = iterate_to_convergence(ctx)
        assert ctx.checkpoint_significance_passed is True
        assert ctx.final_results is not None

    def test_raises_on_bad_data(self):
        """Random noise should fail to converge."""
        rng = np.random.default_rng(42)
        df = pd.DataFrame({
            'y': rng.normal(0, 1, 200),
            'x': rng.normal(0, 1, 200),
            'c1': rng.normal(0, 1, 200),
        })
        ctx = AnalysisContext(data=df, y='y', x='x', controls=['c1'])
        ctx = clean_and_describe(ctx)
        ctx = baseline_regression(ctx)
        with pytest.raises(ConvergenceError):
            ctx = iterate_to_convergence(ctx)


class TestPhase9:
    def test_output_generated(self, ctx_grunfeld, tmp_path):
        ctx = clean_and_describe(ctx_grunfeld)
        ctx = check_multicollinearity(ctx)
        ctx = baseline_regression(ctx)
        ctx.config.output_dir = str(tmp_path)
        ctx = output_tables_figures(ctx)
        assert ctx.final_table_tex is not None
        assert Path(ctx.final_table_tex).exists()
        if ctx.heatmap_path:
            assert Path(ctx.heatmap_path).exists()


# ── Full pipeline ─────────────────────────────────────

class TestFullPipeline:
    def test_grunfeld_end_to_end(self, ctx_grunfeld, tmp_path):
        """Run the complete pipeline on Grunfeld -- the ultimate integration test."""
        ctx_grunfeld.config.output_dir = str(tmp_path)
        ctx_grunfeld.config.max_iterations = 3

        # Manual pipeline steps (so we can control checkpoint behavior)
        ctx = clean_and_describe(ctx_grunfeld)
        ctx = select_variables(ctx, mode="manual")
        ctx = check_multicollinearity(ctx)
        ctx = baseline_regression(ctx)
        ctx = heterogeneity_analysis(ctx)
        ctx = output_tables_figures(ctx)

        # Verify outputs
        assert ctx.desc_stats is not None
        assert ctx.vif_results is not None
        assert ctx.corr_matrix is not None
        assert ctx.baseline_models is not None
        assert len(ctx.baseline_models) >= 3
        assert ctx.final_table_tex is not None

        # Verify key_x is significant in all baseline models
        for label, m in ctx.baseline_models.items():
            p = m['pvalues'].get(ctx.x, 1.0)
            assert p < 0.01, f"Grunfeld {label}: {ctx.x} should be significant, got p={p}"

        # Verify table is compilable LaTeX
        tex_content = Path(ctx.final_table_tex).read_text()
        assert r'\begin{table}' in tex_content
        assert r'\toprule' in tex_content
        assert r'\bottomrule' in tex_content
        assert 'invest' in tex_content.lower() or ctx.y in tex_content
