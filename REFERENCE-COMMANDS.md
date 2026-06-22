# 计量实证分析 — 命令速查卡 (v2.0 Python-First)

> 配合 `econometric-analysis` 技能使用

---

## 一、Python API 速查 (主路径 — Agent 可执行)

### 导入

```python
from src.context import AnalysisContext
from src.config import AnalysisConfig
from pipeline import run_pipeline
```

### 一键执行

```bash
python pipeline.py --data data.csv --y profit --x digital_index \
    --controls size,leverage,age
```

### 分步执行（Agent 可检查中间状态）

```python
from src.phase1_clean import clean_and_describe
from src.phase2_select import select_variables
from src.phase3_vif_corr import check_multicollinearity
from src.phase4_baseline import baseline_regression
from src.phase5_mechanism import mechanism_analysis
from src.phase6_endogeneity import endogeneity_treatment
from src.phase7_heterogeneity import heterogeneity_analysis
from src.phase8_iterate import iterate_to_convergence
from src.phase9_output import output_tables_figures

# Chain: each takes and returns AnalysisContext
ctx = clean_and_describe(ctx)
ctx = select_variables(ctx)
ctx = check_multicollinearity(ctx)      # ctx.checkpoint_vif_passed
ctx = baseline_regression(ctx)          # ctx.baseline_models
ctx = mechanism_analysis(ctx)           # ctx.mediation_results
ctx = endogeneity_treatment(ctx)        # ctx.iv_results
ctx = heterogeneity_analysis(ctx)       # ctx.heterogeneity_results
ctx = iterate_to_convergence(ctx)       # ctx.final_results
ctx = output_tables_figures(ctx)        # ctx.final_table_tex
```

### 检查点介入

```python
# 检查 VIF
if not ctx.checkpoint_vif_passed:
    print("High VIF vars:", {k: v for k, v in ctx.vif_results.items() if v >= 10})
    print("High corr pairs:", ctx.high_corr_pairs)
    ctx.controls.remove('problematic_var')
    ctx = check_multicollinearity(ctx)

# 检查显著性
if not ctx.checkpoint_significance_passed:
    print("Insignificant models:", ctx.final_results)
```

### 配置调整

```python
config = AnalysisConfig(
    p_threshold=0.01,          # 更严格的显著性
    vif_threshold=5.0,         # 更严格的共线性
    max_iterations=8,          # 更多迭代次数
    output_format='html',      # HTML 表格
)
ctx = AnalysisContext(data=df, y='y', x='x', config=config)
```

---

## 二、核心 Python 库对照

| 操作 | Python |
|------|--------|
| OLS | `sm.OLS(y, X).fit(cov_type='HC1')` |
| Panel FE | `PanelOLS(y, X, entity_effects=True, time_effects=True).fit()` |
| Panel RE | `RandomEffects(y, X).fit()` |
| 2SLS/IV | `IV2SLS.from_formula("y ~ exog + [endo ~ iv]", data).fit()` |
| VIF | `variance_inflation_factor(X.values, i)` |
| 相关性 | `df.corr()` |
| 缩尾 | `series.clip(lower_percentile, upper_percentile)` |
| Bootstrap | `np.random.default_rng(seed).choice(n, size=n, replace=True)` |
| 热图 | `seaborn.heatmap(corr_df, annot=True, cmap='RdBu_r')` |
| LaTeX 表 | `df.to_latex()` |

---

## 三、Stata 命令对照 (仅 Phase 4/6/9 对比参考)

### Phase 4: 基准回归

| 操作 | Stata |
|------|-------|
| 混合 OLS | `reg y x, robust` |
| 面板 FE | `xtreg y x, fe` / `reghdfe y x, absorb(id)` |
| 面板 RE | `xtreg y x, re` |
| Hausman | `hausman fe re` |
| 逐步加控制 | `esttab m1 m2 m3 m4 using "table.rtf"` |

### Phase 6: 内生性

| 操作 | Stata |
|------|-------|
| 2SLS | `ivreg2 y exog (endo = iv), robust first` |
| LIML | `ivreg2 y exog (endo = iv), liml` |
| 弱 IV 检验 | `ranktest` (Kleibergen-Paap F > 10) |
| 过度识别 | Hansen J (p > 0.05) |
| 滞后变量 | `by id: gen L_x = x[_n-1]` |
| Heckman | `heckman y x, select(selected = z)` |

### Phase 9: 三线表

| 操作 | Stata |
|------|-------|
| 三线表 | `esttab m* using "table.rtf", star(* 0.10 ** 0.05 *** 0.01) b(3) t(3)` |
| LaTeX | `esttab m* using "table.tex", booktabs compress` |

---

## 四、必备包安装

### Python

```bash
pip install -r requirements.txt
# pandas numpy scipy statsmodels linearmodels matplotlib seaborn
```

### Stata (按需)

```stata
ssc install estout, replace      // esttab
ssc install ivreg2, replace      // 2SLS
ssc install ranktest, replace    // 弱IV
ssc install reghdfe, replace     // 高维FE
ssc install winsor2, replace     // 缩尾
```
