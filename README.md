# review-agent

> 一个轻量、可控、面向工程落地的 **Python GitHub PR 自动代码审查 Agent**。
> 不依赖黑盒编排框架，用纯 Python 实现了「**确定性 Diff 解析与安全护栏 → 语义分组 → 多遍并行只读翻仓探索 → 4 级确定性行号映射 → 独立 Critic 非对称核验 → GitHub 行级评论发布 & 双向 MCP 接入**」的完整闭环，并在 **AACR-Bench v2** 真实开源 PR 上完成了与阿里 `open-code-review` 的同模型正面对标。

![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063)
![Tests](https://img.shields.io/badge/Offline%20Tests-536%20passed-2EA043)
![MCP](https://img.shields.io/badge/Protocol-MCP%20Client%20%26%20Server-111827)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

> 这份 README 既是开源项目主页，也是作者本人的 **AI Agent 工程学习与复盘笔记**——讲原理尽量说人话，讲用法给全步骤，更重要的是把设计之初没考虑到、后来被真实评测打醒的每一次架构演进都坦诚记录下来。

---

## 目录

1. [架构设计：为什么这么搭？参考了谁？](#1-架构设计为什么这么搭参考了谁)
2. [项目结构与设计文档（ADR 演进全览）](#2-项目结构与设计文档adr-演进全览)
3. [支持的功能与详细使用指南](#3-支持的功能与详细使用指南)
4. [项目思考过程：设计盲区与架构演进复盘](#4-项目思考过程设计盲区与架构演进复盘)
5. [AACR-Bench v2 实测效果（与阿里 OCR 正面对标）](#5-aacr-bench-v2-实测效果与阿里-ocr-正面对标)
6. [后续改进方向（Roadmap）](#6-后续改进方向roadmap)

---

## 1. 架构设计：为什么这么搭？参考了谁？

### 1.1 一句话看懂整体流水线

普通玩具版 AI Code Review 往往是“把 `git diff` 拼进一段 Prompt，调一次大模型吐一堆建议”——结果要么**只看 Diff 看不见调用方，漏掉跨文件 Bug**，要么**大模型自己瞎编行号，评论贴歪甚至发不出去**。

`review-agent` 把整个审查拆成**「确定性代码层」与「大模型推理层」协作的 7 步流水线**——让确定性代码干它最擅长的事（解析 Diff、硬拦截密钥、查真实 Git 对象、算精确行号、校验语法），让大模型只干它最擅长的事（读懂业务上下文、顺着调用链找逻辑漏洞）：

```mermaid
flowchart LR
  Entry["入口层<br/>CLI / GitHub Action / MCP Server"] --> Prep["1. 确定性前置层<br/>git merge-base + Diff 解析<br/>密钥硬拦截 + Ruff/Bandit 静态线索"]
  Prep --> Group["2. 语义分组与计划<br/>Planner 聚类（&lt;4文件直走，4+语义分组）<br/>大改动触发只读 Review Plan"]
  Group --> Rev["3. 多遍并行 Reviewer<br/>手写异步 while 循环 + 只读 Git 工具<br/>共享全局预算 + 窗口压缩 + MCP 扩展"]
  Rev --> Res["4. 确定性定位与体检<br/>4 级行号反推（绝不让 LLM 报行号）<br/>Python compile / AST 建议体检"]
  Res --> Crit["5. 独立 Critic 非对称核验<br/>无探索历史盲审 + approve_all 默认放行<br/>保护高危/并发/安全 + IoU&gt;0.6 去重"]
  Crit --> Pass2{"有新发现且<br/>未达最大遍数?"}
  Pass2 -- "是（带已确认摘要新开对话）" --> Rev
  Pass2 -- "否（早停收敛）" --> Out["6. 交付与可观测<br/>CLI 表格 / GitHub 行级评论(422降级)<br/>JSONL 轨迹 + 提示词 SHA256 指纹"]
```

### 1.2 参考了哪些开源项目？为什么不照搬？

本项目在设计阶段重点研究了两个业界代表性开源项目，吸收了它们的实战经验，再用纯 Python 独立做了轻量化重构：

| 参考项目 | 我们吸收的核心思想 | 我们的独立取舍与改造 |
|---|---|---|
| **[alibaba/open-code-review](https://github.com/alibaba/open-code-review)**（Go） | ① 全程只读 Git 对象翻仓（不 `checkout`）；② 语义分组 + 多遍审阅查漏（Pass 1 → 过滤 → 带已确认问题进 Pass 2 → 无新增早停）；③ 共享全局预算与 `approve_all` 保护式 Critic；④ 独立 Markdown 提示词随包发布；⑤ 冷静清晰的分层进度日志。 | 去掉 Go 侧复杂的本地 Session/TUI/多端扫描器体系，保持 Python 单包轻量可嵌入式设计；所有核心状态机用 Pydantic v2 + 100~250 行精简模块实现，全部支持离线单测。 |
| **[qodo-ai/pr-agent](https://github.com/qodo-ai/pr-agent)**（Python） | ① 严格区分 Diff 清洗与 AI 推理的确定性分层；② 不信任大模型输出的行号，靠代码片段反推定位；③ GitHub PR 发布时的 Hunk 校验、降级与防重复评论机制。 | 不引入其重型配置与多平台 webhook 服务，改为“零常驻进程、零数据库”的 CLI / GitHub Action / MCP Server 三合一形态。 |

### 1.3 贯穿全仓库的 5 条核心设计原则

1. **不用黑盒编排框架，手写可控循环**：不引入 LangGraph / LangChain / CrewAI，Agent 核心循环就是 [loop.py](src/review_agent/agents/loop.py) 里一个清晰可读的异步 `while` 循环。轮次限制、预算预检、单工具连续 3 次失败熔断、上下文压缩、临终交卷轮（Grace Round）每一行都透明可控。
2. **绝不让 LLM 自己报行号**：`submit_comment` 工具只要求模型原样摘抄代码片段 `existing_code`，精确 `(start_line, end_line)` 全部交由 [resolver.py](src/review_agent/diff/resolver.py) 的 4 级确定性匹配算出（Hunk 新侧精确/去空白匹配 → 去空行匹配 → 完整新文件匹配 → 跨文件唯一匹配）。对 Python 修改建议还会做缩进对齐 + `compile()` 语法检查 + `AST` 未导入符号体检，不通过自动降级为纯文本，防止给出“一贴就报错”的假建议。
3. **零 Checkout 只读安全边界**：所有探索工具（`file_read` / `code_search` / `file_find` / `file_read_diff`）底层只调用只读 Git 对象命令（`git show`、`git grep`、`git ls-tree`、`git diff`、`git merge-base`），**绝不对不可信 PR 执行 `git checkout` 或任何 Shell 命令**；密钥文件（`.env*` 除模板外、`id_rsa`、`*.pem`、`.netrc` 等）在过滤层最高优先级硬拦截，不可被用户配置覆盖；所有路径强制防 `../` 逃逸。
4. **独立 LLM 网关 + 独立提示词资源**：所有模型调用必须经由 `llm/` 网关（统一重试、超时、错误分类、预算扣减与离线 `FakeProvider` 注入），`diff/` 与 `tools/` 严禁碰大模型；所有长提示词独立存放在 `prompts/*.md` 中，随 wheel 打包并带 SHA256 指纹追踪。
5. **全离线可验证**：所有功能都有完全离线的单元测试（Fake LLM + 临时 `git init` 仓库，**536 条单测约 40 秒跑完，零 API 费用**），每次架构改动都先过离线单测再上真实评测。

---

## 2. 项目结构与设计文档（ADR 演进全览）

### 2.1 目录职责一览

```text
code-review/
├── src/review_agent/
│   ├── config.py                  # Pydantic v2 分层配置（环境变量 > .env > TOML > 默认值）
│   ├── models.py                  # 全局强类型数据契约（FileDiff / CandidateComment / ResolvedComment / RunStats）
│   ├── pipeline.py                # 核心总调度：前置准备 → 分组 → 并发审阅 → 汇总报告
│   ├── cli.py                     # Typer 命令行入口（local / github / mcp-serve）
│   ├── diff/                      # 【确定性层】Unified Diff 状态机、密钥优先过滤、4 级行号反推、AST 建议体检
│   ├── tools/                     # 【只读工具层】Git 对象只读操作（含 merge-base）、Ruff/Bandit 扫描、工具注册表
│   ├── llm/                       # 【独立网关层】统一内部协议、OpenAI 兼容适配器、共享预算池 SharedBudget、工厂
│   ├── prompts/                   # 【提示词资源层】10 份随包发布的 Markdown 模板、白名单单次渲染器与 SHA256 指纹
│   ├── agents/                    # 【Agent 编排层】Planner 分组/计划、Loop 工具循环、压缩、Session 多遍、Critic、去重
│   ├── tracing/                   # 【可观测层】JSONL 事件落盘、脱敏截断、manifest 指纹、终端实时进度流
│   ├── mcp/                       # 【双向 MCP 层】MCP Client（热插拔外部工具）、薄 MCP Server、示例 Issue 服务
│   └── github/                    # 【发布层】GitHub REST 客户端、Hunk 边界校验、422 降级与 IoU 去重发布器
├── tests/                         # 536 条全离线单元测试（零真实 API、零外网依赖）
├── eval/                          # AACR-Bench v2 冻结集构建脚本、评测运行器与分层汇总脚本
├── .github/workflows/             # GitHub Action 自动 PR 审查工作流（签出可信 base + 只读 fetch PR）
└── docs/
    ├── superpowers/specs/         # 主架构设计蓝图（项目起点）
    ├── adr/                       # 架构决策记录 ADR 0001 ~ 0007（完整演进脉络）
    ├── log/                       # 9 题 AACR-Bench 完整运行日志、阿里 OCR 原始产出、官方 Judge 明细与复盘
    └── CODEX_MCP.md               # Codex / Cursor 接入 MCP Server & Client 完整教程
```

### 2.2 ADR 架构决策索引（从初版到现在的演进路线）

如果想把本项目当作 Agent 工程学习材料，建议按顺序翻阅这 7 份简短的 ADR：

| 文档 | 主题 | 解决的核心问题 | 状态 |
|---|---|---|---|
| [主设计蓝图](docs/superpowers/specs/2026-12-03-pr-code-review-agent-design.md) | 总体架构设计 | 确定性层/AI 层分离、只读 Git 安全边界、4 级定位与 Critic 闭环 | 已实现 |
| [ADR 0001](docs/adr/0001-llm-gateway-factory.md) | 独立 LLM 网关与工厂层 | 隔离 `openai` SDK，统一路由、重试、预算预检与离线测试注入 | 已实现 |
| [ADR 0002](docs/adr/0002-multi-group-budget-and-grace-recovery.md) | 多组预算与临终交卷恢复 | 解决多组并发预算分配与轮次/窗口耗尽前的 Grace 补交机制 | 已实现（后续由 ADR 0006 升级） |
| [ADR 0003](docs/adr/0003-plan-task-and-review-recall.md) | 风险计划与召回增强 | 大改动触发 `PLAN_TASK`、原始多行 Diff 透传、动态交卷预留 | 已实现 |
| [ADR 0004](docs/adr/0004-review-passes-search-tracing.md) | 多遍审阅、正则搜索与轨迹记录 | 实现 Pass 1→Critic→Pass 2 查漏闭环、Git ERE 正则搜索、JSONL Trace | 已实现 |
| [ADR 0005](docs/adr/0005-prompt-resource-management.md) | 提示词独立管理 | 将 10 份长提示词迁出为随 wheel 发布的 `.md` 资源，带单次安全渲染与 SHA256 指纹 | 已实现 |
| [ADR 0006](docs/adr/0006-budget-compression-and-loop-pacing.md) | 全局共享预算、窗口压缩与冷静报数 | 共享全局预算池（默认不设硬顶）、剥离思考链防误压缩、保证 Critic 不跳过 | 已实现 |
| [ADR 0007](docs/adr/0007-review-checklist-critic-guard-and-compact-tools.md) | 审查清单、Critic 保护与工具增强 | Critic `approve_all_comments` 快捷放行、行号元信息、紧凑搜索与 Pass 2 摘要 | 已实现 |

---

## 3. 支持的功能与详细使用指南

### 3.1 环境安装与配置

**前置要求**：Python `>= 3.11`、Git、[uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/lixingmax/code-review.git
cd code-review
uv sync
```

**配置优先级**（从高到低）：**CLI 命令行参数 > 进程环境变量 > `.env` 文件 > `review_agent.toml` > 内置默认值**。

#### ① 填写 `.env`（存放密钥与模型端点，已被 `.gitignore` 忽略）

```bash
cp .env.example .env
```

```dotenv
# 兼容任意 OpenAI 协议端点（OpenAI / DeepSeek / 通义千问 / 本地代理等）
LLM_API_KEY=sk-your-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=deepseek-chat
LLM_PROVIDER=openai_compat

# 仅在使用 `review-agent github` 发布 GitHub PR 评论时需要
GITHUB_TOKEN=ghp_your_token
```

#### ② 可选：`review_agent.toml`（存放非敏感运行参数，参考 [review_agent.example.toml](review_agent.example.toml)）

```toml
# 0 表示不设全局 Token 硬上限（推荐，配合 max_rounds 与窗口压缩自然收敛）；正整数表示全局 Token 总预算
max_tokens_budget = 0
max_rounds = 30              # 每个分组每一遍的最大工具探索轮次（默认值 12，深度审阅建议 30~50）
max_review_passes = 2        # 每个分组最多审阅几遍（Pass 1 无新发现自动提前停）
context_window = 128000      # 模型上下文窗口大小（70% 软压缩 / 85% 硬压缩）
max_completion_tokens = 8192 # 单次响应最大输出 Token
max_concurrency = 4          # 多分组最大并发数
enable_static_scan = true    # 自动探测本机 ruff / bandit 提供静态线索（缺失自动降级）
enable_critic = true         # 开启独立 Critic 盲审核验
trace_enabled = true         # 落盘 JSONL 过程轨迹
trace_dir = ".review-agent/runs"

[filters]
include = []                 # 可选：只审匹配 glob 的路径，例如 ["src/**"]
exclude = []                 # 可选：排除测试/文档，例如 ["tests/**", "*.md"]
max_diff_chars = 100000      # 单文件最大 Diff 字符数（敏感文件拦截为硬规则，不受此处覆盖）
```

> 任何配置项也都可以通过 `REVIEW_AGENT_<字段名>` 环境变量覆盖，例如 `REVIEW_AGENT_LLM_TIMEOUT_SECONDS=300`（默认 `120.0` 秒）。

---

### 3.2 功能一：本地 CLI 代码自查（`review-agent local`）

最常用的方式——在提交 PR 之前本地先审一遍自己的改动，终端会实时打印像 `open-code-review` 一样的分层进度日志（分组列表、每轮工具调用、耗时、Token、提交与过滤状态），结束后输出 Rich 表格。

```bash
# 1. 审查当前工作区相对 HEAD 的未提交改动（新建文件需先 git add）
uv run review-agent local --repo /path/to/your-repo --base HEAD

# 2. 审查两个提交之间（例如某个 PR 的 base 和 head）的完整改动，不切分支！
uv run review-agent local \
  --repo /path/to/your-repo \
  --base origin/main \
  --head HEAD \
  --max-rounds 30 \
  --max-tokens-budget 0 \
  --max-review-passes 2 \
  --json-out report.json

# 3. 极速轻量模式（单遍、12 轮、跳过 Critic、不写本地 Trace）
uv run review-agent local --repo . --base HEAD --max-review-passes 1 --max-rounds 12 --no-critic --no-trace
```

**常用参数速查**：
- `--repo`：目标 Git 仓库路径（默认当前目录 `.`）；
- `--base` / `--head`：省略 `--head` 时审工作区相对 `--base` 的改动；提供 `--head` 时自动用 `git merge-base <base> <head>` 计算三点基线，纯只读不切分支；
- `--max-tokens-budget`：`0` 为不限，正数为全局共享 Token 预算；
- `--max-rounds`：单组单遍最大工具轮次；
- `--max-review-passes`：最大审阅遍数（默认 `2`）；
- `--no-critic`：关闭独立 Critic 核验；
- `--trace-dir` / `--no-trace`：自定义轨迹落盘目录（默认 `.review-agent/runs/<run_id>/`，内含 `manifest.json`、`events.jsonl`、`report.json`）或关闭落盘；
- `--json-out`：导出结构化 JSON 报告。

---

### 3.3 功能二：GitHub PR 自动行级评论（`review-agent github` + Action）

支持将审查结果精准贴到 GitHub PR 对应文件的具体代码行下，并在顶部维护一条带隐藏标记的总结评论（重复触发时原地更新，不刷屏；行号落不到 Hunk 边界或遇 HTTP 422 时自动优雅降级到顶部总结区；与已有评论行号重叠 `IoU > 0.6` 时自动去重）。

#### 方式 A：本地安全预览（推荐先 `--dry-run` 看效果，不向 GitHub 写入）

```bash
uv run review-agent github \
  --repo owner/repo-name \
  --pr 123 \
  --workspace /path/to/local-clone \
  --dry-run
```

确认无误后去掉 `--dry-run` 即可真正发布评论。

#### 方式 B：GitHub Action 全自动集成

仓库已内置 [`.github/workflows/ai-review.yml`](.github/workflows/ai-review.yml)，在 PR `opened` / `synchronize`（且非 Draft）时自动运行：
1. **安全签出机制**：Action 始终只签出可信的 `base` 提交并安装 `review-agent`，然后仅通过 `git fetch` 拉取 PR 的只读提交对象，**绝不执行 PR 分支里的任意代码**；
2. 在 GitHub 仓库 **`Settings → Secrets and variables → Actions`** 中配置：
   - **Secrets**：`LLM_API_KEY`（`GITHUB_TOKEN` 由 GitHub 自动注入）；
   - **Variables**：`LLM_BASE_URL`、`LLM_MODEL`；
3. 如果暂时不想自动跑，可以直接在 GitHub 网页 **`Actions → ai-review → ... → Disable workflow`** 一键禁用。

---

### 3.4 功能三：双向 MCP 协议接入（Codex / Cursor & 外部工具）

详细步骤见 [docs/CODEX_MCP.md](docs/CODEX_MCP.md)，简明用法如下：

1. **作为 MCP Server 被 Codex / Cursor 调用**（对话里直接喊它审代码）：
   运行 `uv run review-agent mcp-serve`（通过 `FastMCP` 暴露 `review_local_diff` 与 `review_pr` 两个只读工具），在 Codex `config.toml` 中配置：
   ```toml
   [mcp_servers.review_agent]
   command = "<path/to/code-review>/.venv/bin/python"   # Windows 为 .venv/Scripts/python.exe
   args = ["-m", "review_agent.mcp.server"]
   cwd = "<path/to/code-review>"
   startup_timeout_sec = 20
   tool_timeout_sec = 600
   ```
2. **作为 MCP Client 挂载外部工具**（让审查 Agent 在翻仓时还能顺手查 Issue / 设计文档）：
   在 `review_agent.toml` 中取消注释 `[mcp_servers.issues]` 段即可接入内置示例只读 GitHub Issue 服务（支持 `stdio` 与 `streamable_http`，强制 `allowed_tools` 白名单、15s 超时，且外部工具绝不允许覆盖内置工具名）。

---

### 3.5 功能四：离线单元测试与代码检查

提交任何改动前，都可以零费用本地跑完完整验证：

```bash
# 代码风格与静态检查
uv run ruff check src tests

# 运行全量 536 条离线单元测试（零真实 API、零网络依赖，约 40 秒）
uv run pytest -q
```

---

## 4. 项目思考过程：设计盲区与架构演进复盘

这部分不讲普通的代码 Bug，只复盘我们在整个项目推进过程中，**由于最初架构设计里“少了某个机制”或“想当然了某个假设”，导致在真实开源 PR 上暴露出的 6 个系统性问题，以及我们是怎么用工程架构把它们一个个治好的**。

### 思考 1：以为“一个对话查到底”就够了 → 结果上下文越滚越重、召回暴跌（→ ADR 0004）
- **当初没做什么**：V1/V2 只有一个单遍探索循环，没有把“探索”和“复核查漏”拆开。
- **导致的后果**：PR 稍微复杂一点，模型前几轮被一个局部小线索牵着走，上下文滚到 10 万 token 后注意力严重分散，后面几个文件草草扫一眼就结束；实测 V1/V2 在 7 题配对集上的召回只有 `28.6%`，甚至不如一次性看裸 Diff 的基线！
- **架构解法**：引入显式的 **多遍会话调度（`session.py`）**：Pass 1 正常结束后，立刻对本遍发现做确定性行号定位 → 独立 Critic 核验 → 重叠去重；如果本遍有新增有效发现且未达最大遍数，**新开一段干净对话**进入 Pass 2，去掉旧计划、只携带“已确认问题的紧凑清单”专门查漏；若某一遍无新发现则立刻早停。

### 思考 2：把总预算按 Diff 行数硬切给各分组，且没给收尾阶段留“绿色通道”（→ ADR 0006）
- **当初没做什么**：最初我们按每个分组的改动行数比例，把 20 万总预算静态切块分给每个组，并且 Critic 和临终交卷轮（Grace Round）也要走同一道预算扣减闸门。
- **导致的后果**：
  1. 改了 10 行但牵扯 5 个调用方的关键文件，因为 Diff 小只分到极少预算，刚查两步就被掐断；
  2. 更致命的是，探索阶段把预算花光后，**独立 Critic 核验和临终交卷轮直接因为“预算不足”被跳过**——在一次 10 题实测里，12 次该跑 Critic 的地方竟然被跳过了 10 次，相当于安全气囊在撞车那一刻断电了。
- **架构解法**：彻底废弃静态切片，改成所有分组共享一个全局 `SharedBudget`（默认 `max_tokens_budget = 0` 即不设硬顶，由轮次上限 + 窗口压缩自然兜底）；同时设计了 `final_submission_scope()` 上下文通行证，保证 **Critic 核验与最终补交永远不会被预算闸门拦截**。

### 思考 3：把推理模型的历史思考链（`reasoning_content`）算进了请求上下文估算 → 触发“失忆死循环”
- **当初没做什么**：接入 DeepSeek 这类带深度思考链的模型时，没在 token 估算层区分“本地保存的完整消息”和“下一轮真正发给 API 的 payload”。
- **导致的后果**：每轮 `reasoning_content` 动辄几千字，虽然多轮回放时 API 并不会重传旧轮思考链，但我们的估算器把它们全累加了进去。结果真实上下文才用到 **22%**，系统却以为撞上 **70%** 压缩红线，连续疯狂触发 3 次压缩——把模型刚读过的关键代码反复抹掉，模型只能原地重复翻同一个文件（陷入“土拨鼠之日”失忆空转）；甚至连 `task_done` 工具调用都被误判超长而省略。
- **架构解法**：在协议层抽离 `estimate_request_tokens()`，明确剔除历史轮 `reasoning_content`；同时升级压缩策略，从“粗暴只保留最后 2 轮”改为滑动保留最近完整轮次至窗口的 **40%**，发给压缩摘要器的历史同样剥离思考链，彻底消灭误压缩。

### 思考 4：想当然把 PR 的 `base_commit` 当作旧版本代码 → 没做 `git merge-base`
- **当初没做什么**：早期 `GitRepo` 直接拿传入的 `base_ref` 作为 `side="old"` 的读取基线，并用双点 `base..head` 算 Diff。
- **导致的后果**：真实开源仓库的 PR 分支经常落后 `main` 几十上百个提交。实测 10 题里有 **8 题** 存在 `merge-base(base, head) != base`——例如 `langflow@b1cbdba` 本身只改了 +18/-8 行，但直接拿 `base` 对比竟牵出 814 个文件、5.7 万行主干无关改动，把 Agent 带进无底洞（曾空跑 50 轮 / 106 万 Token！）。
- **架构解法**：在 `tools/git_ops.py` 的只读命令白名单中加入 `merge-base`，初始化时自动计算 `old_ref = git merge-base <base> <head>`，全链路 Diff 与 `side="old"` 读取统一锚定三点共同祖先。修复后 `langflow@b1cbdba` 直接从 **558 秒 / 106 万 Token 骤降到 22 秒 / 3.5 万 Token**。

### 思考 5：提示词过度“施压防漏报” + 分组提示词太简陋 → 模型“不到最后一轮绝不撒手”
- **当初没做什么**：早期为了拉高召回，在提示词里写满“未检查的代码不能说安全”“遇到可疑线索必须查透”，列了 9 大类庞杂检查清单；同时分组提示词只有干巴巴两句话，例子还直接给了拆开写的 `[[0,2],[1,3]]`。
- **导致的后果**：模型被逼成“强迫症审计员”——明明已经看完没问题了，只要轮次还没到 30 轮，就绝不肯调用 `task_done`，导致大量 PR 死磕到第 29~31 轮，Pass 2 在 5 道无新 Bug 的 PR 上合计空烧了 **74 分钟**；同时 4~9 个相关文件经常被拆碎成多个小组重复建立上下文。
- **架构解法**：横向复盘阿里 `open-code-review` 的日志与源码后，我们把提示词改成了**克制精准风格**（明确 `Favor precision over recall`、聚焦新增代码、Pass 2 无新发现立刻 `task_done`），并给分组提示词补齐 4 条语义聚类标准、要求先输出主题 `label` 再归并索引。结果在全部 9 道 PR 上把上限放宽到 **50 轮**，总耗时反而下降 **21.8%**、Token 省 **27.1%**、**0 次撞上限**（旧版 30 轮撞了 7 次），精准率从 `41.7%` 升至 **`47.8%`**。

### 思考 6：早期把长提示词硬编码在 Python 代码里（→ ADR 0005）
- **当初没做什么**：图省事直接把 5 个角色的长提示词写成 `.py` 里的多行字符串。
- **导致的后果**：改一句提示词要翻好几个模块，Git Diff 混在业务逻辑里极难评审；更重要的是，跑评测时如果只记录代码哈希，很难一眼看清“哪一版提示词对应哪一版分数”。
- **架构解法**：将全部 10 份提示词抽离到 `src/review_agent/prompts/*.md`，用标准库 `importlib.resources` + `string.Template` 实现固定白名单与单次安全渲染（Diff 里带 `$HOME` / `${var}` / `{}` / 中文 / CRLF 都绝不会被二次解析），启动时自动校验全部模板并把每份提示词的 SHA256 指纹写进 trace `manifest.json`。

---

## 5. AACR-Bench v2 实测效果（与阿里 OCR 正面对标）

为避免“自己出题自己打分”，项目采用开源基准 **AACR-Bench v2** 冻结的真实 Python 开源 PR（覆盖 `browser-use`、`ComfyUI`、`RAGFlow`、`Langflow`、`vLLM` 五个大型真实项目），全程使用未修改的 **官方 `file_semantic` LLM-as-a-Judge 裁判**（严格采用官方 `summary` 的 `hit_new_gt` 计分口径，**同一标准 Bug 的多条重复命中不重复加分**）。

> **统一实验条件**：评审模型均为 `trae-cn/deepseek-v4.1-flash-max`，独立裁判均为 `trae-cn/glm-5.3-max`。
> 原始 10 题中，`vllm-project/vllm@075f1b5` 在本机默认 `120s` 超时下连续 3 次超时未能完成，因此以下完整归档与对标统计均为完整跑通的 **9 道 PR**（全部脱敏日志、原始产出与官方裁判明细均已开源归档在 **[docs/log/](docs/log/README.md)**）。

### 5.1 全 9 题统一口径官方判分对标（`review-agent` vs 阿里 `open-code-review`）

| 方案（全 9 题，同模型 `deepseek-v4.1-flash-max`） | Precision | Recall | **F1 (Balanced)** | 总耗时 | 总 Token（输出） | 撞上限次数 | 完成率 |
|---|---:|---:|---:|---:|---:|---:|---|
| **阿里 OCR（`--max-tools 50`）** | 40.9% (9/22) | 40.0% (10/25) | **40.4%** | `6,225.7s`* | `7.90M` (`902k`) | — | 8/9（1 题 `partial` 失败） |
| `review-agent` 旧版（30 轮旧提示词） | 41.7% (15/36) | **64.0% (16/25)** | **50.5%** | `10,158.7s` | `13.60M` (`1.82M`) | 7 次 | 9/9（0 报错） |
| **`review-agent` 新版（50 轮阿里风格提示词）** | **47.8% (11/23)** | **48.0% (12/25)** | **47.9%** | **`7,939.8s`** | **`9.91M` (`1.29M`)** | **0 次** | **9/9（0 报错，0 警告）** |

- **对比阿里 OCR（同模型、同等评论数 23 vs 22）**：新版三项指标全面领先——Precision **+6.9 pp**、Recall **+8.0 pp**、F1 **+7.5 pp**，且 9/9 稳定收敛（阿里 `ComfyUI@0bb6023` 出现 8/9 文件 `partial` 失败）。
- **对比旧版 30 轮（Precision vs Recall 权衡）**：新版在放宽到 50 轮的前提下，**0 次撞上限**、总耗时 **-21.8%**、总 Token **-27.1%**（9 题中 7 题明显提速）、Precision 提升 **+6.1 pp** 至全场最高；代价是 `Favor precision over recall` 策略使部分低危/边缘缺陷不再上报，Recall 由 `64.0%` 回落至 `48.0%`。
- **行号定位表现**：全 9 题共 23 条评论，**`23/23 = 100%` 精确匹配到 `hunk_new`**，0 条 `unresolved`。
- **代表性检出案例**：
  - `ragflow@7051234`：仅用 **`360s`**（比阿里 `882s` 快 **2.45 倍**）命中 2 个空匹配隐式返回 `None` 引发 `TypeError` 的核心 Bug，而阿里同题 0 命中；
  - `langflow@9513d15`：`332s` 仅发 3 条即精准定位 `asyncio.Lock` 不可重入死锁、任务取消清理失效等核心并发缺陷（3/4 召回）；
  - `vllm@a800045`：精准定位 `AIMODataset` 硬编码 `dataset_split="train"` 覆盖 `--hf-split` 参数的真实 Bug（阿里同题 0 评论漏报）；
  - `browser-use@72f1585`：比阿里更快（`1,034s` vs `1,224s`）、Token 更省（`1.22M` vs `1.81M`）并实现 2/2 满分召回。

> **历史迭代演进脉络**：早期 V1（20 万切块预算）在 7 题配对集上 F1 仅 `37.5%`，V2 曾一度跌到 `34.3%`；经过 ADR 0004~0007 与上述 6 项系统性改造后，全 9 题统一口径 F1 稳定在 **`47.9%`（旧版强召回档 `50.5%`）**，均显著领先同模型下的阿里 `open-code-review`（`40.4%`）。完整逐题数据、原始日志与客观不足分析请直接查看 **[docs/log/README.md](docs/log/README.md)**。

<details>
<summary>点击展开：AACR-Bench v2 评测复现命令</summary>

1. **生成冻结样本**（零联网、零 API 消耗）：
   ```bash
   uv run python eval/run_aacr_eval.py --prepare-only --limit 10
   ```
2. **运行完整模式评测**（只读 fetch 提交对象，不 checkout PR 代码）：
   ```bash
   uv run python eval/run_aacr_eval.py --mode full --limit 10 --max-tokens-budget 0 --max-rounds 30 --max-review-passes 2
   ```
3. **运行官方 `file_semantic` 裁判**：
   配置好 `JUDGE_BASE_URL` / `JUDGE_API_KEY` / `JUDGE_MODEL` 后，在 AACR-Bench `evaluation/` 目录下执行：
   ```bash
   python -m pipeline run --stage eval --reviewer ocr \
     --dataset /abs/path/to/subset.jsonl \
     --results-dir /abs/path/to/predictions_dir
   ```

</details>

---

## 6. 后续改进方向（Roadmap）

项目目前已经跑通完整工程闭环并拿到扎实的实测数据，接下来有空时会重点推进下面几个很有意思的方向：

1. **实时审查过程可视化（Live Agent Inspector）** *(最想做的功能)*
   - 目前已经有了结构化的 `events.jsonl` 轨迹和实时回调总线（`tracing/context.py`），后续准备在此基础上做一个轻量 **Web / SSE 实时可视化看板**：
   - 在 Agent 跑的过程中像看“侦探破案面板”一样实时看到：PR 被分成了哪几个组、每个分组当前正在翻哪个文件哪几行、顺着哪条调用链在排查、什么时候触发了上下文压缩、每条候选 Bug 是如何通过 4 级定位和 Critic 核验的，既方便平时调优，也非常直观有趣。
2. **默认低噪文件过滤预设与大 PR 超时自适应**
   - 评测复盘中发现，默认把 `tests/*` 和 `*.md` 全送进审阅，既引入了 3 条测试/文档误报，也让 `vllm@075f1b5` 因包含巨型测试文件撞上默认 `120s` 超时。后续计划默认支持可开关的测试/文档过滤预设，并将单次推理默认超时放宽至 `300s`。
3. **Pass 2 差异化预算与“已读文件地图”交接**
   - 目前 Pass 2 会新开干净对话，在无新 Bug 的 PR 上偶尔还会重新翻 15~28 轮已读过的文件。后续可为 Pass 2 单独设置更紧的轮次上限（如 `12~15` 轮），并透传 Pass 1 的精简“已查过文件清单”，避免无效重读。
4. **更细腻的工具窗口与轻量只读符号跳转**
   - 将 `file_read` 单次读取上限从 `300` 行放宽到 `500` 行、`code_search` 上限从 `50` 条放宽到 `100` 条，减少大文件的来回拆读；更进一步可以探索轻量只读 AST/LSP 符号跳转工具（`find_definition` / `find_references`），比纯文本搜索更准、更省轮次。
5. **按语言分片的规则包与团队误报反馈闭环**
   - 借鉴 `open-code-review` 的按扩展名加载规则思路，为 Python / TypeScript / Go / SQL 分别挂载轻量规则文档；并利用 GitHub PR 上开发者对评论的反馈（如 👍/👎 或主动关闭），沉淀成仓库级 `.reviewrules` 误报记忆，越用越懂团队习惯。
6. **多模型成本分层路由（Model Routing）**
   - 利用现有的独立 `llm/` 网关层，把分组、历史压缩、小改动初筛路由到低成本高速模型，把核心并发/安全推理和独立 Critic 核验路由到强推理模型，在不掉 F1 的前提下把单次 PR 的推理成本再砍一半。
