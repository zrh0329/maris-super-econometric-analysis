"""AnalysisContext — the state object that flows through every phase."""

from dataclasses import dataclass, field
from typing import Optional
import pandas as pd

from .config import AnalysisConfig


@dataclass
class AnalysisContext:
    """Shared state flowing through the analysis pipeline v4.0."""

    # -- Input --
    data_original: Optional[pd.DataFrame] = None  # raw data before any cleaning
    data: Optional[pd.DataFrame] = None           # working data
    y: str = ""
    x: str = ""
    controls: list[str] = field(default_factory=list)
    mediator: Optional[str] = None
    moderator: Optional[str] = None
    heterogeneity_var: Optional[str] = None
    heterogeneity_vars: list[str] = field(default_factory=list)
    iv: Optional[str] = None

    # Panel structure
    entity_col: Optional[str] = None
    time_col: Optional[str] = None

    iv_list: list[str] = field(default_factory=list)

    # -- Phase 0: Preprocessing --
    column_rename_map: Optional[dict[str, str]] = None  # old -> new
    column_reverse_map: Optional[dict[str, str]] = None  # new -> old (Chinese)
    cn_en_table_path: Optional[str] = None  # path to 中英文对照表
    dropped_columns: list[str] = field(default_factory=list)  # dropped in Phase 0
    cleaned_data_path: Optional[str] = None  # path to cleaned raw data

    # -- Phase 1: Descriptive --
    desc_stats: Optional[pd.DataFrame] = None
    continuous_vars: list[str] = field(default_factory=list)

    # -- Phase 3: VIF + Correlation --
    vif_results: Optional[dict[str, float]] = None
    corr_matrix: Optional[pd.DataFrame] = None
    high_corr_pairs: list[str] = field(default_factory=list)

    # -- Phase 4: Baseline --
    baseline_models: Optional[dict] = None
    baseline_table_path: Optional[str] = None

    # -- Phase 5: Mechanism --
    mediation_results: Optional[dict] = None
    mediation_table_path: Optional[str] = None
    mediation_iterations: int = 0
    mediation_final_mediator: Optional[str] = None

    moderation_results: Optional[dict] = None
    moderation_table_path: Optional[str] = None
    moderation_iterations: int = 0
    moderation_final_moderator: Optional[str] = None

    # -- Phase 6: Endogeneity (3 methods) --
    iv_results: Optional[dict] = None
    iv_table_path: Optional[str] = None
    iv_iterations: int = 0
    iv_final_iv: Optional[str] = None
    iv_results_2sls: Optional[dict] = None
    iv_results_liml: Optional[dict] = None
    iv_results_lagged: Optional[dict] = None
    dwh_pvalue: Optional[float] = None

    # -- Phase 7: Heterogeneity --
    heterogeneity_results: Optional[dict] = None
    heterogeneity_table_path: Optional[str] = None

    # -- Phase 8: Robustness --
    robustness_results: Optional[dict] = None
    robustness_table_path: Optional[str] = None

    # -- Phase 9: Final output --
    final_results: Optional[dict] = None
    final_table_docx: Optional[str] = None
    final_table_xlsx: Optional[str] = None
    heatmap_path: Optional[str] = None

    # -- Phase 10: LLM Review --
    review_comments: list[str] = field(default_factory=list)
    review_issues: list[str] = field(default_factory=list)

    # -- Phase 11: Final Checklist --
    final_checklist: Optional[dict[str, bool]] = None
    final_checklist_report: Optional[str] = None

    # -- Checkpoint status --
    checkpoint_vif_passed: bool = False
    checkpoint_significance_passed: bool = False

    # -- Log --
    log: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    # -- Shared Word document --
    _word_doc: object = None
    _word_path: str = ""

    # -- AI recommendations --
    recommended_mediators: list[str] = field(default_factory=list)
    recommended_moderators: list[str] = field(default_factory=list)
    recommended_ivs: list[str] = field(default_factory=list)
    recommended_heterogeneity: list[str] = field(default_factory=list)
    recommended_controls: list[str] = field(default_factory=list)
    recommended_y: Optional[str] = None
    recommended_x: Optional[str] = None
    min_controls_suggested: int = 0  # LLM建议的最小控制变量数

    # -- Config --
    config: AnalysisConfig = field(default_factory=AnalysisConfig)

    # -- Helpers --

    def log_step(self, phase: str, message: str) -> None:
        entry = f"[{phase}] {message}"
        self.log.append(entry)
        print(entry)

    def log_error(self, phase: str, message: str) -> None:
        entry = f"[{phase}] ERROR: {message}"
        self.errors.append(entry)
        print(entry)

    @property
    def all_x_vars(self) -> list[str]:
        return [self.x] + self.controls

    @property
    def is_panel(self) -> bool:
        return self.entity_col is not None and self.time_col is not None

    @property
    def output_dir(self):
        from pathlib import Path
        return Path(self.config.output_dir)

    @property
    def summary(self) -> dict:
        return {
            "y": self.y,
            "x": self.x,
            "n_controls": len(self.controls),
            "n_obs": len(self.data) if self.data is not None else 0,
            "vif_passed": self.checkpoint_vif_passed,
            "significance_passed": self.checkpoint_significance_passed,
            "n_models_baseline": len(self.baseline_models) if self.baseline_models else 0,
            "n_errors": len(self.errors),
            "mediator": self.mediator,
            "moderator": self.moderator,
            "iv": self.iv,
            "mediation_iterations": self.mediation_iterations,
            "moderation_iterations": self.moderation_iterations,
            "iv_iterations": self.iv_iterations,
            "n_robustness_checks": len(self.robustness_results) if self.robustness_results else 0,
        }
