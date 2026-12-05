# review-agent

> 轻量、可控、面向真实工程落地的 Python GitHub PR 自动代码审查 Agent。
> 支持 **本地 CLI 自查**、**GitHub Action 自动行级留言**、**双向 MCP 协议接入（Codex / Cursor / 外部工具热插拔）**，并集成 **AACR-Bench v2** 客观评测流程。

![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063)
![MCP](https://img.shields.io/badge/Protocol-MCP%20Client%20%26%20Server-111827)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

---

## 核心特性与工程设计

不同于“把 Diff 一次性丢给大模型”的玩具脚本，也避免引入重型黑盒编排框架，本项目吸收 `alibaba/open-code-review` 与 `qodo-ai/pr-agent` 的实战架构，用纯 Python 构建了一套职责清晰、完全可离线测试的审查流水线：

```mermaid
flowchart LR
  Entry["CLI / GitHub Action / MCP Server"] --> Prep["1. Diff 解析 · 密钥拦截 · 静态线索 (Ruff/Bandit)"]
  Prep --> Plan["2. Planner 大 PR 语义分组"]
  Plan --> Rev["3. 并行 Reviewer 只读翻仓探索<br/>(Git 对象工具 + MCP Client)"]
  Rev --> Res["4. 4 级确定性行号映射<br/>+ Python compile / AST 建议体检"]
  Res --> Crit["5. 独立 Critic 非对称核验<br/>+ IoU > 0.6 重叠去重"]
  Crit --> Out["CLI 报告 / GitHub 行级评论 / AACR-Bench 导出"]
```

### 6 项关键工程实践

1. **可控的纯 Python Agent 运行时**：不依赖黑盒框架，手写异步 `while` 工具循环，内置 **三区上下文压缩**、**单工具连续 3 次失败熔断**、**按改动加权的分组 Token 预算**、以及预算/轮数耗尽前的 **临终交卷轮（Grace Round + `tool_choice="required"` 与瘦身补交）**。
2. **绝不让 LLM 自己报行号**：`submit_comment` 只要求模型摘抄原文 `existing_code`，由确定性 4 级匹配算法（Hunk 新侧 → 去空行 → 完整新文件 → 跨文件唯一匹配）算出精确 `(start_line, end_line)`；对 Python 修改建议先做缩进对齐，再经 `compile()` 语法校验与 `AST` 未导入符号检查，不通过自动降级为纯文本。
3. **零 Checkout 只读安全边界**：所有仓库探索工具（`file_read` / `code_search` / `file_find` / `file_read_diff`）均直接读取 Git 提交对象（支持 `old` / `new` 双侧对比），绝不 `git checkout` 或执行不可信 PR 代码；`.env*`、私钥等敏感路径在过滤链最高优先级硬拦截，不可被用户配置覆盖。
4. **代码级独立 LLM 网关层（[ADR-0001](docs/adr/0001-llm-gateway-factory.md)）**：采用「统一内部契约 + 厂商适配器 + 工厂 + 网关门面」分层设计，彻底隔离 `openai` SDK，统一承载模型路由、指数退避重试、保守预算预检、可读错误分类与离线 `FakeProvider` 注入。
5. **双向 MCP 协议接入**：
   - **MCP Client**：通过 `review_agent.toml` 热插拔挂载外部 `stdio` / `Streamable HTTP` MCP 工具（含 `allowed_tools` 白名单、15s 超时与防覆盖内置工具保护，附带只读 GitHub Issue 示例服务）；
   - **薄 MCP Server**：通过 `FastMCP` 暴露 `review_local_diff` 与 `review_pr`，供 Codex / Cursor 一句话本地自查。
6. **生产级 GitHub 发布防线**：发布前校验 Hunk 边界；批量 `create_review` 遇 HTTP 422 自动将越界评论降级至顶部总结区；通过隐藏标记原地更新总结评论，并对已有评论按行号重叠（IoU > 0.6）去重防刷屏。

---

## 项目结构与设计文档

```text
├── src/review_agent/
│   ├── config.py / models.py      # Pydantic v2 配置与全局数据契约
│   ├── diff/                      # 确定性层：Unified Diff 状态机、密钥优先过滤、4 级行号映射与 AST 体检
│   ├── tools/                     # 只读 Git 对象工具、Ruff/Bandit 静态扫描、工具注册表
│   ├── llm/                       # 独立 LLM 网关层（types / base / adapters / factory / gateway）
│   ├── agents/                    # Planner 分组、并发 Reviewer 循环、独立 Critic 核验、IoU 去重
│   ├── mcp/                       # MCP Client、薄 MCP Server、示例 Issue MCP Server
│   ├── github/                    # GitHub REST 客户端与 422 降级/去重发布器
│   ├── pipeline.py / cli.py       # 核心总调度与 Typer 命令行入口
├── eval/                          # AACR-Bench v2 Python 冻结集运行器与结果汇总脚本
├── tests/                         # 全离线单元测试（Mock/Fake LLM + 临时 Git 仓库，零 API 费用）
├── .github/workflows/ai-review.yml
└── docs/
    ├── superpowers/specs/2026-12-03-pr-code-review-agent-design.md  # 架构设计主蓝图
    ├── adr/0001-llm-gateway-factory.md                              # ADR-0001：独立 LLM 网关与工厂层
    ├── adr/0002-multi-group-budget-and-grace-recovery.md            # ADR-0002：多组加权预算与交卷恢复
    └── CODEX_MCP.md                                                 # Codex / Cursor MCP 完整接入指南
```

---

## 快速开始

### 1. 环境安装与本地 CLI 自查

前置要求：Python >= 3.11、Git、[uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/lixingmax/code-review.git
cd code-review
uv sync

# 复制并填写 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（支持 DeepSeek / Qwen / OpenAI 等任意兼容端点）
cp .env.example .env

# 运行全量离线单元测试（不消耗真实 API）
uv run pytest

# 审查本地工作区相对于 HEAD 的改动（新文件需先 git add）
uv run review-agent local --repo /path/to/your-repo --base HEAD

# 审查两个提交之间的改动并导出完整 JSON 报告
uv run review-agent local --repo /path/to/your-repo --base BASE_SHA --head HEAD_SHA --json-out eval/outputs/report.json
```

### 2. GitHub Action 自动 PR 审查

仓库已内置 [`.github/workflows/ai-review.yml`](.github/workflows/ai-review.yml)，在 PR `opened` / `synchronize` 时自动触发，签出可信 `base` 提交并仅 fetch PR 对象进行只读审查。

1. 将包含工作流的代码合并进目标分支（如 `main`）；
2. 在仓库 **`Settings → Secrets and variables → Actions`** 中配置：
   - **Secrets**：`LLM_API_KEY`
   - **Variables**：`LLM_BASE_URL`、`LLM_MODEL`
3. 发起新 PR 即可自动在代码行下发布精准评论与顶部总结。

如需本地安全预览（只打印将发布内容，不向 GitHub 写入评论）：

```bash
uv run review-agent github --repo owner/name --pr 123 --workspace /path/to/your-repo --dry-run
```

### 3. 接入 Codex / Cursor（MCP Server & Client）

在 Codex 的 `config.toml` 中加入以下配置（路径替换为本机实际路径），无需打包即可在对话中直接喊引擎审本地改动：

```toml
[mcp_servers.review_agent]
# Windows 示例；macOS / Linux 请改为 "<path/to/code-review>/.venv/bin/python"
command = "<path/to/code-review>/.venv/Scripts/python.exe"
args = ["-m", "review_agent.mcp.server"]
cwd = "<path/to/code-review>"
startup_timeout_sec = 20
tool_timeout_sec = 600
```

如需给审查 Agent 挂载外部 MCP 工具（例如内置的只读 GitHub Issue 工具），可在根目录创建 `review_agent.toml`（参考 `review_agent.example.toml`）。详细步骤见 [docs/CODEX_MCP.md](docs/CODEX_MCP.md)。

---

## AACR-Bench v2 客观评测与 v1 实测复盘

为避免主观自评，项目内置 `eval/` 脚本，从 `datasets/aacr-bench/v2/positive_samples.json` 冻结 **10 个 Python 真实开源 PR**（按仓库轮流抽取，覆盖 `browser-use`、`ComfyUI`、`RAGFlow`、`Langflow`、`vLLM` 各 2 个），复用未修改的 **AACR-Bench 官方 `file_semantic` 裁判**（`temperature=0`，独立裁判模型，零 Mock、零 `judge_reason` 报错），对比：

- **`baseline`**：相同 Diff 清洗与 4 级行号映射，单次直接调用模型（无翻仓探索、无 Critic）；
- **`full`**：完整 Multi-Agent 流水线（分组 + 只读翻仓探索 + 静态线索 + 行号映射 + Critic 核验 + 去重）。

### v1 首轮实测结果（2026-12-05）

- **实验配置**：评审模型 `trae-cn/deepseek-v4.1-flash-max`；独立裁判 `trae-cn/glm-5.3-max`；每 PR 上限 `200,000` Token / `12` 轮 / `180s` 超时 / 外部 MCP 禁用。
- **完成率**：原始 20 万预算下 `baseline` 10/10 完成，`full` 9/10 完成（`vllm-project__vllm@075f1b5` 两次均因超时/补交预算不足未交卷）。下表为**双方均成功的 9 对（25 条参考问题）条件配对结果**：

| 模式 | Precision | Recall | Balanced F1 | Diff 召回 | File 召回 | Repo 召回 | 评审 Token | 平均耗时 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **baseline** | 0.560 | 0.600 | 0.579 | 0.400 | 0.600 | 0.800 | 95,506 | 45.01 |
| **full (v1)** | 0.556 | 0.400 | 0.465 | 0.200 | 0.400 | 0.600 | 1,248,416 | 127.29 |

> **统计口径说明**：
> - 上表仅统计成功配对的 9 个 PR 的评审阶段用量（不含下载、裁判与失败重试整轮）；`baseline` 全量 10 PR 独立分数为 P=0.538 / R=0.536 / F1=0.537（不与 9 对结果混分母比较）。
> - **失败样本单独追加实验**：仅将 `vllm-project__vllm@075f1b5` 预算从 20 万提升至 40 万后，完整模式跑满 12 轮（14 次请求含 2 次压缩，328,266 Token，321.4s）正常结束且零报错，但提交了 0 条意见（未覆盖 3 条 Repo 级参考问题）。
> - **典型正向案例**：① `ComfyUI@0bb6023` 中完整模式 GT 覆盖从基线 2/3 提升至 3/3；② `ComfyUI@b55c224` 中 Critic 精准删掉一条防御性提醒（`nitpick_only`），同时保留了全部已定位问题，9 对中 4 级行号映射实现 **0 丢失（100% 命中）**。

### 首轮实测根因诊断与下一步演进（v2 优化方向）

首轮实测诚实暴露出 **v1 完整模式在深度推理模型上 F1 落后基线（-0.114）且 Token 达 13×**。逐案拆解 `.report.json` 并对照 `open-code-review` 源码后，排除了行号映射丢失（0 条）与 Critic 误删（9 PR 仅删 1 条且为真废话），定位到 4 项可复现的架构根因，将作为下一阶段重点演进方向：

1. **缺少 `PLAN_TASK` 全盘风险锚点**：当前 Planner 仅做文件分组，未在探索前先通读全部 Diff 生成风险清单与定向工具计划，导致 Reviewer 无锚点逛 8~13 轮发生注意力偏移（Tunnel Vision）。
2. **Diff 格式与逐文件覆盖纪律不足**：当前将 Diff 以 `json.dumps` 转义为单行字符串传入，且未强制要求逐文件单独过一遍再调用 `task_done`，导致部分小文件被跳过。
3. **上下文窗口偏小与压缩丢进度**：`64k` 窗口配合无结构截断摘要，在多轮大 PR（如 `vllm@075f1b5`）触发 2 次压缩后丢失了待审文件与已查线索；计划升级为 `128k` 窗口 + 5 段结构化压缩模板（保留已确认问题与待查列表）。
4. **推理模型隐藏思考 Token 预算失真**：实测端点单次响应 `output_tokens` 可达 `16,281`（超过 `max_tokens=4096`），需按动态观测到的输出上限校准交卷预留。

<details>
<summary>点击展开：AACR-Bench v2 完整复现步骤（4 步命令）</summary>

1. **生成冻结样本**（零联网、零 API 消耗）：
   ```bash
   uv run python eval/run_aacr_eval.py --prepare-only --limit 10
   ```
2. **分别运行基线与完整模式**（自动按只读方式 fetch 提交对象，不 checkout PR 代码）：
   ```bash
   uv run python eval/run_aacr_eval.py --mode baseline --limit 10
   uv run python eval/run_aacr_eval.py --mode full --limit 10
   ```
3. **配置独立裁判并运行官方 `file_semantic` 评测**：
   复制 `eval/judge.env.example` 到 `eval/outputs/judge.env` 填写裁判配置，在官方评测目录执行：
   ```powershell
   $evalProject = (Get-Location).Path
   Push-Location "$evalProject/开源方案参考/aacr-bench/evaluation"
   uv run --project "$evalProject" --env-file "$evalProject/eval/outputs/judge.env" python -B -m pipeline run --stage eval --reviewer ocr --dataset "$evalProject/eval/outputs/python_v2.jsonl" --results-dir "$evalProject/eval/outputs/comparison/baseline"
   uv run --project "$evalProject" --env-file "$evalProject/eval/outputs/judge.env" python -B -m pipeline run --stage eval --reviewer ocr --dataset "$evalProject/eval/outputs/python_v2.jsonl" --results-dir "$evalProject/eval/outputs/comparison/full"
   Pop-Location
   ```
   > 注意：使用前请确认裁判接口兼容官方 `judge.py` 的 `extra_body` 参数，并核验输出中 `judge_reason` 无报错。
4. **生成分层对比表**：
   ```bash
   uv run python eval/summarize_results.py \
     --baseline eval/outputs/comparison/baseline/metrics_ocr_<timestamp>.json \
     --full eval/outputs/comparison/full/metrics_ocr_<timestamp>.json \
     --sidecar eval/outputs/python_v2.meta.json
   ```

</details>
