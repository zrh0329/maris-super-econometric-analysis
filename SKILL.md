---
name: econometric-analysis
description: >-
  计量经济学实证分析全流程自动化 v4.0（LLM增强，Agent可执行）。从杂乱原始数据开始：AI自动整理+列名重命名→
  LLM变量筛选→VIF→基准回归→中介/调节/内生性(3种)/异质性/稳健性→10张标准化三线表→LLM审稿→终审清单。
  TRIGGER when: 用户提到实证分析、计量回归、基准回归、中介效应、调节效应、内生性、工具变量、异质性、面板数据、固定效应、自动实证、跑回归、三线表、杂乱数据需要清理（需要数据分析清洗做成规范的表格论文的形式）。
  DO NOT TRIGGER when: 纯机器学习预测任务、深度学习、NLP、纯数据可视化。
user-invocable: true
---

# 计量经济学实证分析 v4.0 — 从烂数据到严瑾实证报告

## 铁律（必须遵守，否则拒绝执行）

这条 skill 是一个固定流水线，不是工具箱。你必须按下面12步依次执行，不能跳步、不能换顺序、不能自行发挥。

1. 必须从 `python pipeline.py --data <文件>` 开始，不能手动调单个 phase 函数
2. Phase 0（列名重命名）必须由你（LLM）审查数据后给出建议，不能跳过 → 管道打印了 LLM RENAME PROMPT，你的工作是分析列名数据，生成重命名映射填入 `ctx.column_rename_map`，然后手动调用 `ctx = auto_preprocess(ctx)` 让管道继续
3. Phase 2.5（变量选择）如果y/x未指定，必须由你（LLM）审查数据分析变量并推荐 → 不能跳到别的阶段
4. Phase 8 不能调显著 → 5种稳健性检验全部并列报告，不挑显著的
5. Phase 10 必须执行 → LLM审查结果，不能跳过
6. Phase 11 终审有任何FAIL项必须先修再交付

违反任何一条 = 输出不符合预期，用户会要求重做。

## 工作流

端到端计量经济学实证分析工作流。**v4.0核心理念**：
-  Phase 0：杂乱数据 → AI自动清洗 + LLM列名重命名（中文→简洁英文）
-  Phase 2.5：LLM变量筛选（如果用户没有指定y/x）
-  Phase 8：真·稳健性检验（不是p-hacking，所有规格并列报告）
-  Phase 11：终审10表检查清单（14项自动验证）
-  禁止在合理范围之外调显著（可替换控制变量组合/缩尾比例/模型设定）

## 新流程概览

```
Phase 0  — AI自动整理 + 列名重命名 → 生成 中英文变量对照表 + 清洗后数据
Phase 1  — 数据清洗 + 描述性统计（用最终变量重跑）
Phase 2  — 询问用户/LLM变量选择（y/x/controls/中介/调节/IV/异质性）
Phase 3  — VIF + 相关性分析 [检查点1]
Phase 4  — 基准回归（逐步添加控制变量 + FE）
Phase 5  — 中介效应 + 调节效应
Phase 6  — 内生性处理（3种方法: 2SLS + 滞后变量 + LIML）
Phase 7  — 异质性分析（最多3个分组变量）
Phase 8  — 稳健性检验（3-5种，不挑显著的）
Phase 9  — 输出 Word + Excel（10张标准化三线表）
Phase 10 — LLM审稿（检查系数方向/量级/一致性）
Phase 11 — 终审清单（14项自动检查）
```

**Agent 执行方式（一键自动化）**:
```bash
python pipeline.py --data mydata.csv --y profit --x digital_index \
    --controls size,leverage --mediator rd_intensity \
    --moderator market_competition --iv broadband_distance \
    --entity firm_id --time year
```

**如果y/x未指定 → LLM交互式选择**:
```bash
python pipeline.py --data mydata.csv
# Phase 2.5 会打印数据描述，接下来LLM推荐变量
```

**Agent 程序化调用**:
```python
from src.context import AnalysisContext
from src.config import AnalysisConfig
from pipeline import run_pipeline
from src.phase2_select import set_variables_from_llm

# 1. 加载数据
ctx = AnalysisContext(data=df, entity_col='firm', time_col='year')

# 2. Phase 0: AI预处理（列名重命名需要LLM参与）
ctx = run_pipeline(ctx)  # 一路执行到Phase 2会停下来等变量选择

# 3. LLM选择变量后
ctx = set_variables_from_llm(ctx, y='profit', x='dfi',
    controls=['size','lev','age','mkt_share','rd'],
    mediator='innovation', moderator='competition',
    iv='broadband_dist', heterogeneity_vars=['region','ownership'])

# 4. 继续执行
from src.phase3_vif_corr import check_multicollinearity
from src.phase4_baseline import baseline_regression
# ... 逐个Phase调用
```

---

## Agent 交互执行引导（推荐模式）

对于完整的"从烂数据到报告"流程，推荐**逐步交互执行**：

### Step 0: 加载数据 + Phase 0 预处理

```python
from src.context import AnalysisContext
from src.config import AnalysisConfig
from src.phase0_preprocess import auto_preprocess
from src.phase1_clean import clean_and_describe
from src.phase2_select import select_variables
from src.phase9_output import init_output, save_cn_en_table, save_descriptive_table

import pandas as pd
df = pd.read_excel('raw_data.xlsx')  # 或者 pd.read_csv(...)

ctx = AnalysisContext(data=df, config=AnalysisConfig(output_dir='output'))
ctx = init_output(ctx)
ctx = auto_preprocess(ctx)
```

此时 CLI 会打印 **LLM RENAME PROMPT**——作为 Agent，你应该：
1. 读取 DataFrame 的列名
2. 建议简洁英文名（3-8字符，如 `dfi`, `gdppc`, `npl`）
3. 填入 `ctx.column_rename_map`
4. 或者直接手动重命名数据再传进来

```python
# 手动填入重命名映射（由LLM生成）
ctx.column_rename_map = {
    '数字普惠金融指数': 'dfi',
    '人均国内生产总值': 'gdppc',
    # ...
}
# 重新运行 Phase 0
ctx = auto_preprocess(ctx)
save_cn_en_table(ctx)
```

### Step 1: 数据清洗

```python
ctx = clean_and_describe(ctx)
```

### Step 2: 变量选择

```python
ctx = select_variables(ctx)
```

如果 y/x 未设置，CLI会打印 **LLM SELECTION PROMPT**——作为Agent，你应该：
1. 读取数据概况（打印在CLI里）
2. 推荐 y/x/controls（建议 controls > 5）
3. 推荐 mediator/moderator/IV（看数据中是否有合适的）

```python
from src.phase2_select import set_variables_from_llm

ctx = set_variables_from_llm(ctx,
    y='profit', x='dfi',
    controls=['size', 'lev', 'age', 'mkt_share', 'rd', 'cash'],
    mediator='innovation', moderator='competition',
    iv='broadband_dist', heterogeneity_vars=['region'])
```

### Step 3-8: 分析流水线

```python
from src.phase3_vif_corr import check_multicollinearity
from src.phase4_baseline import baseline_regression
from src.phase5_mechanism import mechanism_analysis
from src.phase6_endogeneity import endogeneity_treatment
from src.phase7_heterogeneity import heterogeneity_analysis
from src.phase8_robustness import robustness_checks
from src.phase9_output import *

ctx = check_multicollinearity(ctx)
save_vif_table(ctx); save_corr_table(ctx)

ctx = baseline_regression(ctx)
ctx = mechanism_analysis(ctx)
ctx = endogeneity_treatment(ctx)
ctx = heterogeneity_analysis(ctx)
ctx = robustness_checks(ctx)
```

### Step 9: 输出

```python
ctx = output_tables_figures(ctx)
```

### Step 10: LLM审稿

```python
from src.phase10_review import llm_review
ctx = llm_review(ctx)
# Agent 审查输出，评估是否有不合理之处
```

### Step 11: 终审

```python
from src.phase11_final_check import final_checklist
ctx = final_checklist(ctx)
```

---

## 模块结构

```
maris-super-econometric-analysis/
├── SKILL.md                      # 本文件
├── WORKFLOW.md                   # Agent执行协议（必读）
├── pipeline.py                   # 顶层入口（一键全流程）
├── requirements.txt
├── example_usage.py
├── src/
│   ├── config.py                 # 所有可调参数
│   ├── context.py                # 流水线共享状态
│   ├── utils.py                  # 共享工具函数
│   ├── phase0_preprocess.py      # AI自动清洗+列名重命名
│   ├── phase1_clean.py           # 数据清洗（描述性统计在Phase 9输出）
│   ├── phase2_select.py          # 变量筛选 + LLM推荐
│   ├── phase3_vif_corr.py        # VIF + 相关性
│   ├── phase4_baseline.py        # 基准回归
│   ├── phase5_mechanism.py       # 中介 + 调节
│   ├── phase6_endogeneity.py     # 3种内生性方法(2SLS+Lagged+LIML)
│   ├── phase7_heterogeneity.py   # 异质性分析
│   ├── phase8_robustness.py      # 稳健性检验（自动过滤不一致项）
│   ├── phase9_output.py          # 10张标准三线表+Excel+热图
│   ├── phase10_review.py         # LLM审稿
│   └── phase11_final_check.py    # 终审清单
├── tests/
│   └── test_pipeline.py
└── output/                       # 输出目录
```

---

## 10张标准输出表

| # | 表名（中/英） | Word | Excel | 说明 |
|---|------|------|-------|------|
| 1 | 中英文变量对照表 / CN-EN Variable Mapping | ✅ | ✅ | Phase 0 |
| 2 | 描述性统计 / Descriptive Statistics | ✅ | ✅ | **仅最终模型使用的变量** |
| 3 | 方差膨胀因子检验 / VIF Multicollinearity | ✅ | ✅ | VIF + 1/VIF |
| 4 | 相关性矩阵 / Correlation Matrix | ✅ | ✅+PNG | Pearson r 热图 |
| 5 | 基准回归结果 / Baseline Regression | ✅ | ✅+系数明细 | 多规格对比 |
| 6 | 中介效应分析 / Mediation Analysis | ✅ | ✅+Bootstrap CI | 三步法+Sobel |
| 7 | 调节效应分析 / Moderation Analysis | ✅ | ✅ | 交互项+简单斜率 |
| 8 | 异质性分析 / Heterogeneity Analysis | ✅ | ✅ | 分组回归+Chow检验 |
| 9 | 内生性处理 / Endogeneity: IV Comparison | ✅ | ✅+各方法明细 | 2SLS+Lagged+LIML |
| 10 | 稳健性检验 / Robustness Checks | ✅ | ✅ | **自动过滤不一致项** |

### 输出优化说明

- **Descriptive Statistics** 在Phase 9用最终变量重跑，只包含 y/x/controls/mediator/moderator/IV，不包含无关变量
- **Robustness Checks** 自动与基准回归比较：方向不一致或不显著的检查自动从报告中移除，保证稳健性表只展示"通过的检验"
- **Excel** 包含Word所有表格 + 额外明细（原始系数、Bootstrap CI、各内生性方法单独明细）
- **表格标题** 先中文后英文双语
- **变量名** 全英文，仅表1中英文对照表含中文

---

## 三线表格式标准

```
               (1) OLS        (2) +Controls   (3) Panel FE
dfi            0.128***        0.113***        0.088***
              (0.010)         (0.011)         (0.013)
size                            0.310***        0.308***
                              (0.037)         (0.043)
----------------------------------------------------------------
Controls       No              Yes             Yes
Entity FE      No              No              Yes
Time FE        No              No              Yes
N              220             220             220
adj.R2         0.812           0.837           0.724
----------------------------------------------------------------
Robust standard errors in parentheses.
* p<0.10, ** p<0.05, *** p<0.01
```

---

## Anti-Patterns（v4.0 特别强调）

### [FAIL] Phase 8 迭代直到显著

```python
# BAD v3.0: 不显著就log变换→删离群值→缩尾→直到p<0.05（这就是p-hacking）
# GOOD v4.0: 跑5种独立稳健性检验，全部并列报告，不挑显著的那个
from src.phase8_robustness import robustness_checks
ctx = robustness_checks(ctx)  # 5种规格，全部报告
```

### [FAIL] 跳过 Phase 0 直接分析

```python
# BAD: 用中文列名跑回归
# GOOD: Phase 0 重命名 + 生成中英文对照表
ctx = auto_preprocess(ctx)
```

### [FAIL] 忽视内生性

```python
# BAD: 只跑OLS就下结论
# GOOD: 3种内生性方法并行比较
ctx = endogeneity_treatment(ctx)  # 2SLS + Lagged + LIML
```

### [FAIL] 不检查最终清单就交付

```python
# BAD: 出了表就直接给用户
# GOOD: 跑终审检查
ctx = final_checklist(ctx)
# 查看是否有FAIL项
```

---

## 变量角色速查

| 角色 | ctx 字段 | 说明 |
|------|----------|------|
| 因变量 | `ctx.y` | LLM推荐或用户指定 |
| 核心自变量 | `ctx.x` | LLM推荐或用户指定 |
| 控制变量 | `ctx.controls` | LLM建议5个以上 |
| 中介变量 | `ctx.mediator` | LLM推荐或用户指定 |
| 调节变量 | `ctx.moderator` | LLM推荐或用户指定 |
| 工具变量 | `ctx.iv` | LLM推荐或用户指定 |
| 异质性变量 | `ctx.heterogeneity_vars` | 最多3个 |

---

## Quick Reference

| 步骤 | 核心函数 | Agent动作 |
|------|----------|-----------|
| Phase 0 | `auto_preprocess(ctx)` | **必须** 审核列名重命名、确认 |
| Phase 1 | `clean_and_describe(ctx)` | 自动执行 |
| Phase 2 | `select_variables(ctx)` | **如果y/x未指定 必须** LLM选择 |
| Phase 3 | `check_multicollinearity(ctx)` | VIF不通过→调整controls |
| Phase 4 | `baseline_regression(ctx)` | 检查系数方向 |
| Phase 5 | `mechanism_analysis(ctx)` | 自动迭代候选变量 |
| Phase 6 | `endogeneity_treatment(ctx)` | 3种方法自动跑 |
| Phase 7 | `heterogeneity_analysis(ctx)` | 最多3分组 |
| Phase 8 | `robustness_checks(ctx)` | 5种规格，不能调显著 |
| Phase 9 | `output_tables_figures(ctx)` | 自动生成 |
| Phase 10 | `llm_review(ctx)` | **必须** LLM审查结果 |
| Phase 11 | `final_checklist(ctx)` | **必须** 自动14项检查，FAIL先修 |

---

> 计量经济学的核心不是跑出一个显著的 p 值，
> 而是建立可靠、可复现、经济学意义清晰的因果推断链条。
> **v4.0 的设计哲学：不p-hack，不藏结果，全部并列。**
