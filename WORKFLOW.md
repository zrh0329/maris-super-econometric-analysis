# WORKFLOW — 执行协议（Agent 必须遵守）

> 你（Agent）被触发执行本 skill 时，必须按以下流程执行。
> **任何偏离都需要向用户解释原因并得到明确许可。**

## 执行协议（10步）

### Step 1: 加载数据
```bash
python pipeline.py --data <用户文件路径>
```
如果用户只给了文件没传参数，先跑这个。**不要替用户猜变量名称**。

### Step 2: Phase 0 — 列名重命名（这是你的任务）

管道打印出 `LLM RENAME PROMPT` 后，你必须：
1. 读取打印出的列信息（列名、dtype、sample值）
2. 为每一列生成简洁英文名（3-8字符）
3. **在代码中填入 `ctx.column_rename_map`**
4. 继续执行 `ctx = auto_preprocess(ctx)`
5. Phase 0 结束后保存中英文对照表

❌ 不能跳过这步
❌ 不能直接手动改列名（会丢失映射关系）

### Step 3: Phase 1 — 数据清洗
自动执行。

### Step 4: Phase 2.5 — 变量选择（这是你的任务）

如果 y/x 未指定，管道打印 `LLM SELECTION PROMPT`，你必须：
1. 读取数据概况（每个变量的 mean/sd/min/max）
2. 推荐 y（因变量）、x（核心自变量）
3. 推荐 controls（建议5个以上）
4. 推荐 mediator、moderator、IV
5. 执行 `set_variables_from_llm()` 将选择写入 ctx

### Step 5-9: Phase 3-7 自动分析
按 pipeline 流程自动执行。你不需要干预。

### Step 10: Phase 8 — 稳健性检验
自动执行。**不要试图挑显著的**——5种规格全部并列报告。

### Step 11: Phase 10 — LLM审稿（这是你的任务）
Phase 10 打印审稿报告后，你必须：
1. 阅读所有结果
2. 检查系数方向是否符合理论
3. 检查量级是否合理
4. 给出 PASS/WARN/FAIL 评估

### Step 12: Phase 11 — 终审检查
检查结果。**任何 FAIL 项必须先修复再交付给用户。**

## 禁止行为

1. 跳过任何一个 phase
2. 自己写新代码替代 phase 模块函数
3. 手动改列名（用 column_rename_map）
4. Phase 8 迭代直到显著
5. 跳过 Phase 10 审稿
6. 终审有 FAIL 项直接交付

## 简单版备忘

```
看到"LLM RENAME PROMPT" → 你去重命名
看到"LLM SELECTION PROMPT" → 你选变量
看到"LLM EMPIRICAL REVIEW" → 你审稿
看到"FINAL CHECKLIST" → 修FAIL项

其余步骤 → pipeline.py 自动执行
```
