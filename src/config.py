"""Global configuration for the econometric analysis pipeline v4.0.

All tunable parameters live here so the Agent can adjust them
without modifying individual phase modules.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AnalysisConfig:
    """Master configuration for the entire analysis pipeline v4.0."""

    # Significance
    p_threshold: float = 0.05
    p_threshold_strict: float = 0.01
    p_threshold_lenient: float = 0.10

    # Multicollinearity
    vif_threshold: float = 10.0
    vif_threshold_strict: float = 5.0
    corr_threshold: float = 0.7

    # Data cleaning
    winsor_pct: tuple[float, float] = (1.0, 99.0)
    cooksd_threshold: float = 4.0

    # Mediation
    bootstrap_reps: int = 1000

    # Instrumental variables
    iv_f_stat_threshold: float = 10.0
    # 3 endogenous methods: '2sls', 'lagged', 'liml'
    endogenous_methods: list[str] = field(default_factory=lambda: ['2sls', 'lagged', 'liml'])

    # Robustness: number of checks to run
    robustness_count: int = 3  # 3-5 recommended

    # Iteration — now only for reasonable adjustments, not p-hacking
    max_iterations: int = 3

    # Output
    output_dir: str = "output"
    output_format: str = "both"  # 'docx', 'xlsx', 'both'
    figure_dpi: int = 300

    # Reproducibility
    random_seed: int = 42

    # -- Candidate variable pools for auto-iteration --
    candidate_mediators: list[str] = field(default_factory=list)
    candidate_moderators: list[str] = field(default_factory=list)
    candidate_ivs: list[str] = field(default_factory=list)

    # Auto-iteration switches
    auto_iterate_mechanism: bool = True
    auto_iterate_iv: bool = True

    # Heterogeneity: up to 3 grouping variables
    heterogeneity_vars: list[str] = field(default_factory=list)

    # Phase 0: preprocessing
    rename_strategy: str = "concise"  # 'concise' or 'descriptive'
    max_rename_attempts: int = 3
