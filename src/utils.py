"""Shared utility functions used across phase modules (v4.0)."""

import numpy as np
import pandas as pd
from typing import Optional


# ── Data cleaning ────────────────────────────────────

def winsorize_series(series: pd.Series, lower_pct: float = 1.0, upper_pct: float = 99.0) -> pd.Series:
    lower = np.percentile(series.dropna(), lower_pct)
    upper = np.percentile(series.dropna(), upper_pct)
    return series.clip(lower, upper)


def winsorize_dataframe(df: pd.DataFrame, cols: list[str],
                        lower_pct: float = 1.0, upper_pct: float = 99.0) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = winsorize_series(df[col], lower_pct, upper_pct)
    return df


def identify_continuous_vars(df: pd.DataFrame, exclude: Optional[list[str]] = None) -> list[str]:
    exclude = exclude or []
    candidates = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in candidates if c not in exclude]


def remove_outliers_cooksd(y: np.ndarray, X: np.ndarray, threshold: float = 4.0) -> np.ndarray:
    from statsmodels.api import OLS
    n = len(y)
    model = OLS(y, X).fit()
    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    return cooks_d < (threshold / n)


# ── Variable transformation ──────────────────────────

def center_variable(series: pd.Series) -> pd.Series:
    return series - series.mean()


def standardize_variable(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / series.std(ddof=1)


def minmax_normalize(series: pd.Series) -> pd.Series:
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(0.0, index=series.index)
    return (series - mn) / (mx - mn)


# ── Formatting ──────────────────────────────────────

def significance_stars(p: float) -> str:
    if p < 0.01: return "***"
    elif p < 0.05: return "**"
    elif p < 0.10: return "*"
    return ""


def format_pvalue(p: float, stars: bool = True) -> str:
    s = significance_stars(p) if stars else ""
    return f"{p:.4f}{s}"


# ── Column rename heuristic (Phase 0 fallback) ─────

def suggest_concise_name(chinese_name: str, col_idx: int = 0) -> str:
    """Generate concise English column name from Chinese (heuristic fallback)."""
    mapping = {
        '省': 'province', '省份': 'province', '城市': 'city', '年份': 'year',
        '数字普惠金融指数': 'dfi', '数字普惠金融': 'dfi',
        '养老保险覆盖率': 'pension_cov', '商业养老保险深度': 'pension_depth',
        '养老金替代率': 'replacement_rate',
        '金融深度': 'fin_depth', '金融稳定性': 'fin_stability',
        '不良贷款率': 'npl', '人均国内生产总值': 'gdppc', '人均GDP': 'gdppc',
        '对外开放程度': 'open', '消费者物价指数': 'cpi',
        '产业结构': 'industry', '城镇化率': 'urban', '政府干预': 'gov',
        '技术创新': 'innovation', '人力资本': 'human_cap',
        '固定资产投资': 'fixed_inv', '外商直接投资': 'fdi',
        '人口老龄化': 'aging', '老年人口抚养比': 'old_dep',
        '金融机构存款余额': 'deposit', '金融机构贷款余额': 'loan',
        '地区生产总值': 'gdp', '地区GDP': 'gdp',
    }
    if chinese_name in mapping:
        return mapping[chinese_name]
    for cn, en in mapping.items():
        if chinese_name.startswith(cn):
            return en
    return f"var_{col_idx}"


# ── Entropy method ──────────────────────────────────

def entropy_weight_index(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    data = df[cols].dropna().copy()
    n, m = data.shape
    for col in cols:
        mn, mx = data[col].min(), data[col].max()
        if mx == mn:
            data[col] = 0.0
        else:
            data[col] = (data[col] - mn) / (mx - mn) + 1e-10
    col_sums = data.sum(axis=0)
    p = data / col_sums
    k = 1.0 / np.log(n)
    entropy = -k * (p * np.log(p)).sum(axis=0)
    weights = (1 - entropy) / (1 - entropy).sum()
    composite = (data * weights).sum(axis=1)
    mn_c, mx_c = composite.min(), composite.max()
    if mx_c > mn_c:
        composite = (composite - mn_c) / (mx_c - mn_c)
    return composite


# ── Model summary extractors ─────────────────────────

def extract_model_stats(fit_result) -> dict:
    info: dict = {}
    try: info["params"] = fit_result.params.to_dict()
    except: info["params"] = {}
    try: info["pvalues"] = fit_result.pvalues.to_dict()
    except: info["pvalues"] = {}
    try: info["tvalues"] = fit_result.tvalues.to_dict()
    except: info["tvalues"] = {}
    try: info["bse"] = fit_result.bse.to_dict()
    except: info["bse"] = {}
    try: info["rsquared"] = fit_result.rsquared
    except: info["rsquared"] = None
    try: info["rsquared_adj"] = fit_result.rsquared_adj
    except: info["rsquared_adj"] = None
    try: info["nobs"] = int(fit_result.nobs)
    except: info["nobs"] = None
    try: info["fstat"] = float(fit_result.fvalue)
    except: info["fstat"] = None
    try: info["f_pvalue"] = float(fit_result.f_pvalue)
    except: info["f_pvalue"] = None
    return info


# ── LLM Prompts ──────────────────────────────────────

def build_rename_prompt(df_sample: pd.DataFrame) -> str:
    cols_info = []
    for i, c in enumerate(df_sample.columns):
        dtype = str(df_sample[c].dtype)
        sample_vals = df_sample[c].dropna().head(3).tolist()
        sample_str = str(sample_vals[:3])[:80]
        cols_info.append(f"  {i}. '{c}' (dtype={dtype}, samples={sample_str})")
    prompt = f"""You are helping rename Chinese column names to concise English variable names for econometric analysis.

Current columns:
{chr(10).join(cols_info)}

Rules:
1. Use VERY concise names (3-8 chars preferred), like 'dfi', 'gdppc', 'npl', 'open'
2. Use snake_case for multi-word: 'fin_depth', 'pension_cov'
3. Keep common econometric conventions: 'ln_gdp', 'gdp_pc', 'cpi', 'fdi'
4. NEVER translate long phrases — abbreviate

Return ONLY a Python dict mapping old names to new names:
{{"old_name1": "new_name1", "old_name2": "new_name2"}}
No explanation, no markdown, just the dict.
"""
    return prompt


def parse_rename_dict(llm_output: str) -> dict[str, str]:
    import re
    match = re.search(r'\{.*\}', llm_output.strip(), re.DOTALL)
    if match:
        try:
            return eval(match.group(0))
        except:
            pass
    result = {}
    for line in llm_output.strip().split('\n'):
        if ':' in line and '->' not in line:
            parts = line.split(':', 1)
            if len(parts) == 2:
                old = parts[0].strip().strip('"\'')
                new = parts[1].strip().strip('",\' ').strip('"\'')
                if old and new:
                    result[old] = new
    return result


def profile_data_for_llm(df: pd.DataFrame) -> str:
    lines = []
    lines.append(f"Dataset: {df.shape[0]} rows x {df.shape[1]} columns\n")
    for col in df.columns:
        dtype = df[col].dtype
        n_miss = int(df[col].isnull().sum())
        miss_pct = n_miss / len(df) * 100
        n_unique = df[col].nunique()
        try:
            is_num = np.issubdtype(dtype, np.number)
        except TypeError:
            is_num = False
        if is_num:
            desc = df[col].describe()
            lines.append(f"  {col} (numeric, missing={n_miss}/{miss_pct:.0f}%)")
            lines.append(f"    range=[{desc['min']:.3f}, {desc['max']:.3f}], "
                        f"mean={desc['mean']:.3f}, sd={desc['std']:.3f}")
        elif str(dtype) in ('object', 'string') and n_unique < 30:
            lines.append(f"  {col} (categorical, {n_unique} cats, missing={n_miss})")
        else:
            lines.append(f"  {col} (other, {n_unique} unique)")
    return '\n'.join(lines)
