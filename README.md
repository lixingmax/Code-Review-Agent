<div align="center">
  <h1>Code-Review-Agent</h1>
  <p><strong>轻量、可控、纯 Python 实现的 PR 自动代码审查 Agent</strong></p>
  <p>只读 Git 翻仓探索 · 4 级确定性行号反推 · 独立 Critic 盲审核验 · CLI / GitHub Action / MCP 三合一</p>

  <p>
    <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square" /></a>
    <img alt="Python >=3.11" src="https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?style=flat-square&logo=python&logoColor=white" />
    <img alt="Pydantic v2" src="https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square" />
    <img alt="Offline Tests: 536 passed" src="https://img.shields.io/badge/Offline_Tests-536_passed-2EA043?style=flat-square" />
    <img alt="MCP Client & Server" src="https://img.shields.io/badge/MCP-Client_%26_Server-111827?style=flat-square" />
    <img alt="Platform: Windows | macOS | Linux" src="https://img.shields.io/badge/Platform-Windows_%7C_macOS_%7C_Linux-0078D6?style=flat-square" />
  </p>
</div>

---

## 简介

**Code-Review-Agent**（CLI 与包名：`review-agent`）是一个不依赖 LangGraph / LangChain 等黑盒编排框架、零数据库、零常驻进程的纯 Python 代码审查 Agent，设计灵感源自 [alibaba/open-code-review](https://github.com/alibaba/open-code-review) 与 [qodo-ai/pr-agent](https://github.com/qodo-ai/pr-agent)。

它不会把整段 `git diff` 粗暴塞给大模型碰运气，而是将**确定性工程约束**与**可控多轮 Agent 推理**分离：Agent 通过只读 Git 工具顺着调用链排查真实跨文件缺陷，再经由确定性行号反推、语法体检与独立 Critic 核验后输出精准评论。

---

## AACR-Bench v2 实测对比

在开源代码审查基准 **[AACR-Bench v2](https://huggingface.co/datasets/Alibaba-Aone/aacr-bench)** 冻结的真实 Python 开源 PR（覆盖 `browser-use`、`ComfyUI`、`RAGFlow`、`Langflow`、`vLLM`）上，采用未修改的**官方 `file_semantic` LLM-as-a-Judge 裁判**（严格按官方 `hit_new_gt` 口径，同一标准 Bug 重复命中不重复加分），与阿里 `open-code-review` 进行同模型正面对标。

> **统一实验条件**：评审模型 `deepseek-v4.1-flash-max`，独立裁判 `glm-5.3-max`。原始 10 题中 `vllm-project/vllm@075f1b5` 在本机默认 `120s` 超时下未能完成，下表为完整跑通的 **9 道 PR** 统计结果。

| 方案（9 道真实 PR，同模型） | Precision | Recall | **F1** | 总耗时 | 总 Token（输出） | 撞上限次数 | 完成率 |
|---|---:|---:|---:|---:|---:|---:|---|
| 阿里 `open-code-review`（`--max-tools 50`） | 40.9% (9/22) | 40.0% (10/25) | **40.4%** | `6,225.7s` | `7.90M` (`902k`) | — | 8/9（1 题 `partial`） |
| **`review-agent`（`--max-rounds 50`）** | **47.8% (11/23)** | **48.0% (12/25)** | **47.9%** | `7,939.8s` | `9.91M` (`1.29M`) | **0 次** | **9/9（0 报错）** |

- **三项核心指标全面领先**：同等评论规模（23 vs 22）下，Precision **+6.9 pp**、Recall **+8.0 pp**、F1 **+7.5 pp**，9/9 稳定收敛（阿里在 `ComfyUI@0bb6023` 出现 `partial` 失败）。
- **行号定位 100% 命中**：全部 23 条评论 **`23/23` 精确映射至 `hunk_new`**，0 条未定位。
- **典型真实检出**：准确捕获 `ragflow@7051234` 隐式返回 `None` 导致的 `TypeError`、`langflow@9513d15` 的 `asyncio.Lock` 不可重入死锁与任务取消清理失效、`vllm@a800045` 硬编码 `dataset_split="train"` 覆盖 CLI 参数等跨文件/并发缺陷。

<details>
<summary>展开查看：AACR-Bench v2 评测复现命令</summary>

```bash
# 1. 生成冻结样本（零联网、零 API 消耗）
uv run python eval/run_aacr_eval.py --prepare-only --limit 10

# 2. 运行完整模式评测（只读 fetch 提交对象，不 checkout PR 代码）
uv run python eval/run_aacr_eval.py --mode full --limit 10 --max-tokens-budget 0 --max-rounds 50 --max-review-passes 2

# 3. 使用 AACR-Bench 官方 evaluation/ 目录运行 file_semantic 裁判
python -m pipeline run --stage eval --reviewer ocr \
  --dataset /abs/path/to/subset.jsonl \
  --results-dir /abs/path/to/predictions_dir
```

</details>

---

## 核心设计：确定性工程 × 可控 Agent

普通 AI Code Review 常见的三大痛点是**漏看跨文件上下文**、**LLM 瞎编行号导致评论贴歪**、**单次长对话越滚越乱**。本项目的核心原则是把**不能出错的步骤交给确定性代码**，把**需要理解业务的推理交给可控 Agent**：

### 确定性工程层（硬约束）
- **零 `checkout` 只读安全边界**：所有探索工具（`file_read` / `code_search` / `file_find` / `file_read_diff`）底层只调用只读 Git 对象命令（`git show`、`git grep`、`git ls-tree`、`git diff`、`git merge-base`），绝不对不可信 PR 执行 `git checkout` 或 Shell 命令。
- **敏感文件最高优先级拦截**：`.env*`（模板除外）、`id_rsa`、`*.pem`、`.netrc` 等密钥文件在过滤层硬拦截，不可被用户配置覆盖，所有路径严格防 `../` 逃逸。
- **4 级确定性行号反推 + 语法体检**：模型只摘抄原文片段 `existing_code`，由 [resolver.py](src/review_agent/diff/resolver.py) 逐级精确反推行号；Python 代码建议额外通过 `compile()` 与 AST 未导入符号检查，不通过自动降级为纯文本。
- **GitHub 稳健发布**：行号落不到 Hunk 边界或遇 HTTP 422 时自动降级到顶部汇总评论；`IoU > 0.6` 自动去重，重复运行原地更新总结不刷屏。

### 可控 Agent 层（动态探索）
- **手写透明异步循环**：核心循环位于 [loop.py](src/review_agent/agents/loop.py)，轮次控制、预算预检、单工具连续 3 次失败熔断、临终补交（Grace Round）与窗口压缩全部清晰可控。
- **语义分组 + 多遍早停**：4 个以上文件自动语义聚类并发审阅；Pass 1 经定位与 Critic 核验后，若有新发现则携已确认摘要新开干净对话进入 Pass 2 查漏，无新增立即早停。
- **独立 Critic 无历史盲审**：Critic 看不到 Reviewer 的探索历史，只基于代码证据核验真伪，默认放行高危/并发/安全缺陷、拦截纯风格挑刺与误报。
- **独立网关与提示词资源**：`llm/` 统一封装重试、超时、共享预算与离线 `FakeProvider`；全部 10 份长提示词存放在 `src/review_agent/prompts/*.md` 随 wheel 发布并记录 SHA256 指纹。

### 执行流水线

```mermaid
flowchart TD
  A["入口层：CLI / GitHub Action / MCP Server"] --> B["1. 确定性前置：git merge-base + Diff 解析 + 密钥硬拦截 + 静态线索"]
  B --> C["2. 语义分组与计划：Planner 聚类（4+ 文件分组 / 大改动生成 Plan）"]
  C --> D["3. 多遍并行 Reviewer：手写异步循环 + 只读 Git 工具 + 窗口压缩"]
  D --> E["4. 确定性定位与体检：4 级行号反推 + Python 语法/AST 校验"]
  E --> F["5. 独立 Critic 核验：无历史盲审 + IoU > 0.6 重叠去重"]
  F --> G{"有新发现且未达最大遍数？"}
  G -- "是（携已确认摘要新开对话）" --> D
  G -- "否（早停收敛）" --> H["6. 输出交付：CLI 表格 / GitHub 行级评论 / MCP 报告"]
```

<details>
<summary>展开查看：从真实 PR 评测中沉淀的 6 项关键工程改造</summary>

| 早期设计盲区 | 真实 PR 暴露的后果 | 最终工程解法 |
|---|---|---|
| 单遍长对话查到底 | 上下文滚到 10 万 Token 后注意力分散，早期 7 题召回仅 `28.6%` | 引入 `session.py` 多遍调度：Pass 1 → 定位/Critic → 新开干净对话携带已确认清单进 Pass 2，无新发现早停 |
| 按 Diff 行数切分预算 | 小 Diff 跨文件改动被提前掐断；预算耗尽直接跳过 Critic | 改为全局共享 `SharedBudget`（默认 `0` 不限）+ `final_submission_scope()`，保证 Critic 与补交永不跳过 |
| 历史思考链计入上下文估算 | 推理模型 `reasoning_content` 导致仅占 22% 窗口就反复压缩、失忆空转 | `estimate_request_tokens()` 剥离历史思考链；压缩改为滑动保留最近完整轮次至 40% 窗口 |
| 直接拿 `base` 做旧侧对比 | PR 落后主干时拉出大量无关文件（单题曾空跑 106 万 Token） | 全链路锚定 `git merge-base <base> <head>`，该题直接降至 22 秒 / 3.5 万 Token |
| 过度施压提示词 + 简陋分组 | 模型死磕轮次上限不肯结束、空烧时间且分组过碎 | 改为克制精准提示词（`Favor precision over recall`）+ 4 条语义聚类规则，0 次撞上限 |
| 长提示词硬编码在 Python 中 | 业务逻辑与 Prompt Diff 混杂，难以追踪评测版本 | 10 份提示词迁出为 `prompts/*.md` 随 wheel 发布，单次 `string.Template` 渲染防注入 + SHA256 指纹 |

</details>

---

## 快速开始

### 前置要求
- **Python >= 3.11**、**Git**、**[uv](https://docs.astral.sh/uv/)**

### 安装与配置

```bash
git clone https://github.com/lixingmax/Code-Review-Agent.git
cd Code-Review-Agent
uv sync
cp .env.example .env
```

编辑 `.env`（支持任意 OpenAI 协议兼容端点，如 OpenAI / DeepSeek / 通义千问 / 本地代理等）：

```dotenv
LLM_API_KEY=sk-your-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=deepseek-chat
LLM_PROVIDER=openai_compat

# 仅在使用 GitHub PR 评论发布或读取 PR 元数据时需要
GITHUB_TOKEN=ghp_your_token
```

---

## 使用方式

### 1. 本地 CLI 审查（`review-agent local`）

```bash
# 审查目标仓库相对 HEAD 的未提交改动（新建文件需先 git add）
uv run review-agent local --repo /path/to/your-repo --base HEAD

# 审查当前分支相对 main 的全部改动（纯只读 merge-base，不切分支）
uv run review-agent local --repo /path/to/your-repo --base origin/main --head HEAD --max-rounds 30

# 轻量极速模式（单遍、12 轮、跳过 Critic、不写日志）
uv run review-agent local --repo . --base HEAD --max-review-passes 1 --max-rounds 12 --no-critic --no-trace
```

| 常用参数 | 默认值 | 说明 |
|---|---:|---|
| `--repo` | `.` | 目标 Git 仓库路径 |
| `--base` / `--head` | `HEAD` / 无 | 省略 `--head` 审未提交改动；同时提供时按 `git merge-base` 对比 |
| `--max-rounds` | `12` | 单组单遍最大工具轮次（深度审阅建议 `30`~`50`） |
| `--max-review-passes` | `2` | 最大审阅遍数（某遍无新增自动早停） |
| `--max-tokens-budget` | `0` | 全局共享 Token 上限（`0` 为不限） |
| `--no-critic` | 关闭 | 跳过独立 Critic 核验 |
| `--no-trace` / `--trace-dir` | 写 `.review-agent/runs` | 关闭日志落盘或指定输出目录 |
| `--json-out` | 无 | 导出结构化 JSON 报告 |

### 2. 双向 MCP 协议接入（Codex / Cursor / Claude Code）

只需在一处安装本项目，即可通过 MCP 审查本机**任意其他 Git 仓库**，被审仓库全程只读、零文件写入。

#### 作为 MCP Server 被 AI 编程工具调用

暴露 `review_local_diff(repo_path, base_ref="HEAD", head_ref=None)` 与 `review_pr(repo, pr_number, repo_path=".")` 两个只读工具：

- **Codex**（`~/.codex/config.toml`）：
  ```toml
  [mcp_servers.review_agent]
  command = "<path/to/Code-Review-Agent>/.venv/Scripts/python.exe"  # Linux/macOS 为 .venv/bin/python
  args = ["-m", "review_agent.mcp.server"]
  cwd = "<path/to/Code-Review-Agent>"
  startup_timeout_sec = 20
  tool_timeout_sec = 600
  ```
- **Cursor / Claude Code 等标准客户端**（JSON）：
  ```json
  {
    "mcpServers": {
      "review_agent": {
        "command": "<path/to/Code-Review-Agent>/.venv/Scripts/python.exe",
        "args": ["-m", "review_agent.mcp.server"],
        "cwd": "<path/to/Code-Review-Agent>"
      }
    }
  }
  ```

#### 作为 MCP Client 挂载外部只读工具

在 `review_agent.toml` 中配置 `[mcp_servers.<name>]`（见 [review_agent.example.toml](review_agent.example.toml)），支持 `stdio` 与 `streamable_http`，强制 `allowed_tools` 白名单与 15s 超时，外部工具不允许覆盖内置工具名。

### 3. GitHub PR 评论与 Action 自动审查

- **本地安全预览**（先 `--dry-run`，不向 GitHub 写入）：
  ```bash
  uv run review-agent github --repo owner/repo-name --pr 123 --workspace /path/to/local-clone --dry-run
  ```
- **GitHub Action 自动集成**：内置工作流模板见 [.github/workflows/ai-review.yml](.github/workflows/ai-review.yml)（始终只签出可信 `base` 并只读 `fetch` PR 对象）。在仓库 **Settings → Secrets and variables → Actions** 配置：
  - **Secrets**：`LLM_API_KEY`（`GITHUB_TOKEN` 自动注入）
  - **Variables**：`LLM_BASE_URL`、`LLM_MODEL`

---

## 配置与运行日志

**配置优先级**（从高到低）：`CLI 参数` > `环境变量（REVIEW_AGENT_*）` > `.env` > `review_agent.toml` > `内置默认值`。完整模板见 [.env.example](.env.example) 与 [review_agent.example.toml](review_agent.example.toml)。

| 配置项（`review_agent.toml`） | 环境变量 | 默认值 | 说明 |
|---|---|---:|---|
| `max_rounds` | `REVIEW_AGENT_MAX_ROUNDS` | `12` | 单组单遍最大工具调用轮次 |
| `max_review_passes` | `REVIEW_AGENT_MAX_REVIEW_PASSES` | `2` | 最大审阅遍数 |
| `max_tokens_budget` | `REVIEW_AGENT_MAX_TOKENS_BUDGET` | `0` | 全局共享 Token 上限（`0` 为不限） |
| `context_window` | `REVIEW_AGENT_CONTEXT_WINDOW` | `128000` | 上下文窗口大小（70% 软压缩 / 85% 硬压缩） |
| `llm_timeout_seconds` | `REVIEW_AGENT_LLM_TIMEOUT_SECONDS` | `120.0` | 单次模型请求超时（秒） |
| `enable_critic` | `REVIEW_AGENT_ENABLE_CRITIC` | `true` | 是否启用独立 Critic 盲审 |
| `enable_static_scan` | `REVIEW_AGENT_ENABLE_STATIC_SCAN` | `true` | 自动探测本机 `ruff` / `bandit` 提供线索 |
| `trace_enabled` | `REVIEW_AGENT_TRACE_ENABLED` | `true` | 是否落盘运行轨迹日志 |
| `trace_dir` | `REVIEW_AGENT_TRACE_DIR` | `.review-agent/runs` | 日志目录（相对路径按**当前工作目录 `cwd`** 解析） |

> **关于运行日志（Trace）**：每次审查默认在**服务进程 `cwd`** 下的 `.review-agent/runs/<run_id>/` 生成 `manifest.json`、`events.jsonl` 与 `report.json`，**不会写入被审查的其他项目**。如需关闭落盘，可通过 `--no-trace`、`.env` 中 `REVIEW_AGENT_TRACE_ENABLED=false` 或 `review_agent.toml` 中 `trace_enabled = false` 关闭。

---

## 项目结构与开发测试

```text
Code-Review-Agent/
├── src/review_agent/
│   ├── config.py / models.py / pipeline.py / cli.py  # 配置、数据契约、总调度与 CLI
│   ├── diff/       # Unified Diff 状态机、密钥硬拦截、4 级行号反推、AST 体检
│   ├── tools/      # 只读 Git 对象操作（含 merge-base）、Ruff/Bandit 扫描、工具注册表
│   ├── llm/        # 独立 LLM 网关、OpenAI 兼容适配器、共享预算池 SharedBudget
│   ├── prompts/    # 10 份随包发布的 Markdown 提示词、单次安全渲染器与 SHA256 指纹
│   ├── agents/     # Planner 分组、Loop 循环、窗口压缩、Session 多遍、Critic、去重
│   ├── tracing/    # JSONL 轨迹落盘、脱敏截断、manifest 指纹、实时进度流
│   ├── mcp/        # MCP Client、薄 MCP Server、示例 Issue 服务
│   └── github/     # GitHub REST 客户端、Hunk 边界校验、422 降级与 IoU 去重发布器
├── tests/                  # 536 条全离线单元测试
├── eval/                   # AACR-Bench v2 评测运行器与汇总脚本
├── datasets/aacr-bench/    # AACR-Bench 公开基准数据（Apache-2.0，见 NOTICE）
├── .github/workflows/      # GitHub Action 自动 PR 审查工作流
└── LICENSE                 # MIT License
```

```bash
uv run ruff check src tests   # 代码风格与静态检查
uv run pytest -q              # 全量 536 条离线单元测试（零 API、零联网）
```

### Roadmap
- **Live Agent Inspector**：基于现有 `events.jsonl` 与实时回调总线打造轻量 Web / SSE 审查过程可视化看板。
- **大 PR 自适应与低噪预设**：提供可开关的 `tests/*` / `*.md` 过滤预设，并优化大文件推理超时。
- **Pass 2 精简交接**：透传 Pass 1 已查文件地图并收紧 Pass 2 轮次上限，减少无新缺陷时的重复阅读。
- **轻量只读符号跳转**：引入只读 AST/LSP `find_definition` / `find_references`，进一步减少文本搜索轮次。
- **多模型分层路由**：基于独立 `llm/` 网关将分组与压缩路由至轻量模型，核心推理与 Critic 使用强推理模型。

---

## 开源协议

- 本项目源代码与评测脚本采用 **[MIT License](LICENSE)** 开源。
- `datasets/aacr-bench/` 目录下的第三方基准测试数据源自 [AACR-Bench](https://huggingface.co/datasets/Alibaba-Aone/aacr-bench)（arXiv:2601.19494），遵循原项目的 **Apache License 2.0**（详见 [datasets/aacr-bench/NOTICE](datasets/aacr-bench/NOTICE)）。
