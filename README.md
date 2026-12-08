# Code-Review-Agent (`review-agent`)

> 一个轻量、可控、纯 Python 实现的 **GitHub PR 自动代码审查 Agent**（灵感源自 [alibaba/open-code-review](https://github.com/alibaba/open-code-review) 与 [qodo-ai/pr-agent](https://github.com/qodo-ai/pr-agent)）。
> 不依赖 LangGraph / LangChain 等黑盒编排框架，零数据库、零常驻进程，支持 **本地 CLI / GitHub Action / MCP Server & Client** 三种接入形态，并在 **AACR-Bench v2** 真实开源 PR 上完成了同模型官方裁判对标。

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063)
![Tests](https://img.shields.io/badge/Offline%20Tests-536%20passed-2EA043)
![MCP](https://img.shields.io/badge/Protocol-MCP%20Client%20%26%20Server-111827)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

## 核心特点

- **零 `checkout` 只读安全边界**：所有代码翻仓工具底层仅调用只读 Git 对象命令（`git show` / `git grep` / `git ls-tree` / `git diff` / `git merge-base`），绝不切分支、不执行 Shell；密钥文件（`.env*`、私钥等）最高优先级硬拦截，防 `../` 路径逃逸。
- **绝不让 LLM 报行号**：模型只摘抄原文片段 `existing_code`，由 [resolver.py](src/review_agent/diff/resolver.py) 做 **4 级确定性行号反推**；Python 代码建议额外经过 `compile()` 语法与 AST 未导入符号体检，不通过自动降级为文本。
- **多遍探索 + 独立 Critic 盲审**：手写可控异步循环（[loop.py](src/review_agent/agents/loop.py)），支持语义分组、窗口自适应压缩、独立 Critic 无历史核验与 `IoU > 0.6` 去重，Pass 1 无新发现自动早停。
- **全离线可测试**：536 条离线单元测试（Fake LLM + 临时 `git init` 仓库），约 40 秒跑完，零 API 费用。

---

## 快速开始

**环境要求**：Python `>= 3.11`、Git、[uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/lixingmax/Code-Review-Agent.git
cd Code-Review-Agent
uv sync
cp .env.example .env
```

编辑 `.env`，填入任意 OpenAI 协议兼容端点（OpenAI / DeepSeek / 通义千问 / 本地代理等）：

```dotenv
LLM_API_KEY=sk-your-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=deepseek-chat
LLM_PROVIDER=openai_compat

# 仅在使用 GitHub PR 评论发布或读取 PR 元数据时需要
GITHUB_TOKEN=ghp_your_token
```

运行第一次本地审查：

```bash
# 1. 审查目标仓库相对 HEAD 的未提交改动（新建文件需先 git add）
uv run review-agent local --repo /path/to/your-repo --base HEAD

# 2. 审查分支相对 main 的全部改动（纯只读 merge-base，不切分支）
uv run review-agent local --repo /path/to/your-repo --base origin/main --head HEAD --max-rounds 30

# 3. 轻量极速模式（单遍、12 轮、关闭 Critic、不写日志）
uv run review-agent local --repo . --base HEAD --max-review-passes 1 --max-rounds 12 --no-critic --no-trace
```

---

## 使用方式

### 1. 本地 CLI（`review-agent local`）

| 常用参数 | 默认值 | 说明 |
|---|---:|---|
| `--repo` | `.` | 目标 Git 仓库路径 |
| `--base` / `--head` | `HEAD` / 无 | 省略 `--head` 审工作区未提交改动；同时指定时自动按 `git merge-base` 对比 |
| `--max-rounds` | `12` | 单分组单遍最大工具轮次（深度审阅建议 `30`~`50`） |
| `--max-review-passes` | `2` | 最大审阅遍数（某遍无新发现自动早停） |
| `--max-tokens-budget` | `0` | 全局共享 Token 预算，`0` 表示不设硬上限 |
| `--no-critic` | 关闭 | 跳过独立 Critic 盲审核验 |
| `--no-trace` / `--trace-dir` | 写 `.review-agent/runs` | 关闭日志落盘，或指定轨迹目录 |
| `--json-out` | 无 | 导出结构化 JSON 审查报告 |

### 2. GitHub PR 自动审查（`review-agent github` & Action）

- **本地安全预览**（强烈建议先加 `--dry-run`，只预览不向 GitHub 写入）：
  ```bash
  uv run review-agent github --repo owner/repo-name --pr 123 --workspace /path/to/local-clone --dry-run
  ```
- **GitHub Action 自动集成**：工作流模板位于 [.github/workflows/ai-review.yml](.github/workflows/ai-review.yml)（只签出可信 `base` 分支并只读 `fetch` PR 对象，绝不执行 PR 中的任意代码）。在目标仓库 **Settings → Secrets and variables → Actions** 配置：
  - **Secrets**：`LLM_API_KEY`（`GITHUB_TOKEN` 由 GitHub 自动注入）
  - **Variables**：`LLM_BASE_URL`、`LLM_MODEL`

### 3. 双向 MCP 协议接入

只需在一处安装本项目，即可通过 MCP 审查本机**任意其他 Git 仓库**，无需复制到目标项目。

#### 作为 MCP Server（供 Codex / Cursor / Claude Code 调用）

提供两个只读工具：`review_local_diff(repo_path, base_ref="HEAD", head_ref=None)` 与 `review_pr(repo, pr_number, repo_path=".")`（均不改文件、不发 GitHub 评论）。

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

#### 作为 MCP Client（让审查 Agent 调用外部只读工具）

在 `review_agent.toml` 中配置 `[mcp_servers.<name>]`（参考 [review_agent.example.toml](review_agent.example.toml)），支持 `stdio` 与 `streamable_http`，强制 `allowed_tools` 白名单与 15s 超时，外部工具不允许覆盖内置工具名。

---

## 配置与日志（Trace）说明

**配置优先级**（从高到低）：`CLI 参数` > `环境变量（REVIEW_AGENT_*）` > `.env` > `review_agent.toml` > `内置默认值`。完整示例见 [.env.example](.env.example) 与 [review_agent.example.toml](review_agent.example.toml)。

| 配置项（`review_agent.toml`） | 环境变量 | 默认值 | 说明 |
|---|---|---:|---|
| `max_rounds` | `REVIEW_AGENT_MAX_ROUNDS` | `12` | 单组单遍最大工具调用轮次 |
| `max_review_passes` | `REVIEW_AGENT_MAX_REVIEW_PASSES` | `2` | 最大审阅遍数 |
| `max_tokens_budget` | `REVIEW_AGENT_MAX_TOKENS_BUDGET` | `0` | 全局共享 Token 上限（`0` 为不限） |
| `context_window` | `REVIEW_AGENT_CONTEXT_WINDOW` | `128000` | 上下文窗口（70% 软压缩 / 85% 硬压缩） |
| `llm_timeout_seconds` | `REVIEW_AGENT_LLM_TIMEOUT_SECONDS` | `120.0` | 单次模型请求超时（秒） |
| `enable_critic` | `REVIEW_AGENT_ENABLE_CRITIC` | `true` | 是否开启独立 Critic 核验 |
| `enable_static_scan` | `REVIEW_AGENT_ENABLE_STATIC_SCAN` | `true` | 自动探测本机 `ruff` / `bandit` 提供线索 |
| `trace_enabled` | `REVIEW_AGENT_TRACE_ENABLED` | `true` | 是否落盘运行轨迹日志 |
| `trace_dir` | `REVIEW_AGENT_TRACE_DIR` | `.review-agent/runs` | 日志输出根目录（相对路径按**当前工作目录 `cwd`** 解析） |

### 日志落在哪里？怎么关？

- **不会污染被审项目**：日志按**服务进程的工作目录 `cwd`**（即运行命令或 MCP 配置的 `cwd`）下的 `.review-agent/runs/<run_id>/` 写入，包含 `manifest.json`（配置与提示词 SHA256 指纹）、`events.jsonl`（脱敏过程事件）与 `report.json`（最终报告），**绝不会写入被审的外部仓库**。
- **关闭日志落盘**（三选一）：
  1. CLI 临时关闭：加 `--no-trace`
  2. `.env` 全局关闭（对 MCP 调用同样生效）：`REVIEW_AGENT_TRACE_ENABLED=false`
  3. `review_agent.toml` 关闭：`trace_enabled = false`

---

## 架构概览

### 流水线设计

```mermaid
flowchart LR
  Entry["入口层<br/>CLI / GitHub Action / MCP"] --> Prep["1. 确定性前置层<br/>merge-base + Diff 解析<br/>密钥硬拦截 + 静态线索"]
  Prep --> Group["2. 语义分组与计划<br/>Planner 聚类 + 风险计划"]
  Group --> Rev["3. 多遍并行 Reviewer<br/>手写异步循环 + 只读 Git 工具<br/>共享预算 + 窗口压缩"]
  Rev --> Res["4. 确定性定位与体检<br/>4 级行号反推<br/>Python 语法/AST 校验"]
  Res --> Crit["5. 独立 Critic 核验<br/>无历史盲审 + IoU 去重"]
  Crit --> Pass2{"有新发现且<br/>未达最大遍数?"}
  Pass2 -- "是（新开对话查漏）" --> Rev
  Pass2 -- "否（早停收敛）" --> Out["6. 输出与交付<br/>CLI / GitHub 评论 / MCP"]
```

### 目录结构

```text
Code-Review-Agent/
├── src/review_agent/
│   ├── config.py / models.py / pipeline.py / cli.py  # 配置、数据契约、总调度与 CLI
│   ├── diff/       # Unified Diff 解析、密钥优先过滤、4 级行号反推、AST 建议体检
│   ├── tools/      # 只读 Git 对象操作（含 merge-base）、Ruff/Bandit 扫描、工具注册表
│   ├── llm/        # 独立 LLM 网关、OpenAI 兼容适配器、共享预算池 SharedBudget
│   ├── prompts/    # 10 份随 wheel 打包的 Markdown 提示词、单次安全渲染器与 SHA256 指纹
│   ├── agents/     # Planner 分组、Loop 循环、窗口压缩、Session 多遍、Critic、去重
│   ├── tracing/    # JSONL 轨迹落盘、脱敏截断、manifest 指纹、实时进度流
│   ├── mcp/        # MCP Client（外挂只读工具）、薄 MCP Server、示例 Issue 服务
│   └── github/     # GitHub REST 客户端、Hunk 校验、422 降级与 IoU 去重发布器
├── tests/                  # 536 条全离线单元测试
├── eval/                   # AACR-Bench v2 评测运行器与汇总脚本
├── datasets/aacr-bench/    # AACR-Bench 公开基准数据（Apache-2.0，见目录下 NOTICE）
├── .github/workflows/      # GitHub Action 自动 PR 审查工作流
└── LICENSE                 # MIT License
```

### 架构演进中的 6 个关键踩坑与解法

<details>
<summary>点击展开：从真实开源 PR 评测中提炼的 6 项核心工程改造</summary>

| 早期踩坑 | 暴露出的真实问题 | 最终架构解法 |
|---|---|---|
| **单遍长对话查到底** | 上下文滚到 10 万 Token 后注意力分散，早期 7 题召回仅 `28.6%` | 引入 `session.py` 多遍调度：Pass 1 → 定位/Critic → 新开干净对话携带已确认清单进 Pass 2，无新发现早停 |
| **按 Diff 行数切分预算** | 小 Diff 跨文件高危改动被提前掐断；预算耗尽直接跳过 Critic（曾 12 次跳过 10 次） | 改为全局 `SharedBudget`（默认 `0` 不设硬顶）+ `final_submission_scope()`，保证 Critic 与补交永不跳过 |
| **思考链计入上下文估算** | 推理模型 `reasoning_content` 导致实际占用仅 22% 就反复触发压缩，引发失忆循环 | 新增 `estimate_request_tokens()` 剔除历史思考链；压缩改为滑动保留最近完整轮次至 40% 窗口 |
| **直接用 `base` 做旧侧对比** | PR 分支落后主干时拉出大量无关 Diff（10 题中 8 题踩坑，单题曾空跑 106 万 Token） | 全链路改为 `git merge-base <base> <head>` 三点基线，该题降至 22 秒 / 3.5 万 Token |
| **提示词过度施压防漏报** | 模型死磕到轮次上限不肯结束，空烧 74 分钟且分组过碎 | 改为克制精准风格（`Favor precision over recall`）+ 4 条语义聚类标准；放宽至 50 轮反而省 27.1% Token 且 0 次撞上限 |
| **长提示词硬编码在 Python 中** | Diff 混杂业务逻辑，评测难以追踪提示词版本 | 全部 10 份提示词迁出为 `prompts/*.md` 随 wheel 发布，单次 `string.Template` 渲染防注入 + SHA256 指纹 |

</details>

---

## AACR-Bench v2 实测对比

在开源基准 **AACR-Bench v2** 冻结的真实 Python PR（覆盖 `browser-use`、`ComfyUI`、`RAGFlow`、`Langflow`、`vLLM`）上，使用未修改的**官方 `file_semantic` LLM-as-a-Judge 裁判**（严格按官方 `hit_new_gt` 口径，同一 Bug 重复命中不重复加分）与阿里 `open-code-review` 进行同模型正面对标。

> **实验条件**：评审模型 `deepseek-v4.1-flash-max`，独立裁判 `glm-5.3-max`。原始 10 题中 `vllm-project/vllm@075f1b5` 在本机默认 `120s` 超时下未能完成，下表为完整跑通的 **9 道 PR** 统一统计。

| 方案（全 9 题，同模型） | Precision | Recall | **F1** | 总耗时 | 总 Token（输出） | 撞上限次数 | 完成率 |
|---|---:|---:|---:|---:|---:|---:|---|
| 阿里 `open-code-review`（`--max-tools 50`） | 40.9% (9/22) | 40.0% (10/25) | **40.4%** | `6,225.7s` | `7.90M` (`902k`) | — | 8/9（1 题 `partial`） |
| `review-agent` 旧版（30 轮强召回提示词） | 41.7% (15/36) | **64.0% (16/25)** | **50.5%** | `10,158.7s` | `13.60M` (`1.82M`) | 7 次 | 9/9（0 报错） |
| **`review-agent` 新版（50 轮精准提示词）** | **47.8% (11/23)** | **48.0% (12/25)** | **47.9%** | **`7,939.8s`** | **`9.91M` (`1.29M`)** | **0 次** | **9/9（0 报错）** |

- **对比阿里 OCR**：同等评论数（23 vs 22）下三项指标全面领先——Precision **+6.9 pp**、Recall **+8.0 pp**、F1 **+7.5 pp**，9/9 稳定收敛。
- **对比旧版 30 轮**：新版 0 次撞上限、耗时 **-21.8%**、Token **-27.1%**、Precision **+6.1 pp** 至全场最高（代价是部分低危边缘缺陷不再上报，Recall 回落至 `48.0%`）。
- **行号定位**：23 条评论 **`23/23 = 100%`** 精准命中 `hunk_new`，0 条未定位。

<details>
<summary>点击展开：评测复现命令</summary>

```bash
# 1. 生成冻结样本（零联网、零 API 消耗）
uv run python eval/run_aacr_eval.py --prepare-only --limit 10

# 2. 运行完整模式评测（只读 fetch 提交对象，不 checkout PR 代码）
uv run python eval/run_aacr_eval.py --mode full --limit 10 --max-tokens-budget 0 --max-rounds 30 --max-review-passes 2

# 3. 使用 AACR-Bench 官方 evaluation/ 目录运行 file_semantic 裁判
python -m pipeline run --stage eval --reviewer ocr \
  --dataset /abs/path/to/subset.jsonl \
  --results-dir /abs/path/to/predictions_dir
```

</details>

---

## 开发测试与后续计划

```bash
uv run ruff check src tests   # 代码风格与静态检查
uv run pytest -q              # 全量 536 条离线单元测试（零 API、零联网）
```

**Roadmap**
- **Live Agent Inspector**：基于现有 `events.jsonl` 与回调总线构建轻量 Web/SSE 实时审查可视化看板。
- **大 PR 自适应与低噪预设**：默认提供可开关的 `tests/*` / `*.md` 过滤预设，并放宽大文件推理超时。
- **Pass 2 精简交接**：透传 Pass 1 已查文件地图并收紧 Pass 2 轮次上限，减少无新缺陷时的重复阅读。
- **轻量只读符号跳转**：引入只读 AST/LSP `find_definition` / `find_references`，进一步减少文本搜索轮次。
- **多模型分层路由**：基于独立 `llm/` 网关将分组与压缩路由到轻量模型，核心推理与 Critic 使用强推理模型。

---

## 开源协议（License）

- 本项目源代码与评测脚本采用 **[MIT License](LICENSE)** 开源。
- `datasets/aacr-bench/` 目录下的第三方基准测试数据源自 [AACR-Bench](https://huggingface.co/datasets/Alibaba-Aone/aacr-bench)（arXiv:2601.19494），遵循原项目的 **Apache License 2.0**（详见 [datasets/aacr-bench/NOTICE](datasets/aacr-bench/NOTICE)）。
