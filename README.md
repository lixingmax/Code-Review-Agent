# Code-Review-Agent

一个用 Python 写的 Git / GitHub PR 代码审查工具（命令行名 `review-agent`），思路参考了 [alibaba/open-code-review](https://github.com/alibaba/open-code-review) 和 [qodo-ai/pr-agent](https://github.com/qodo-ai/pr-agent)。

支持本地命令行、GitHub Action 和 MCP 三种使用方式。整个项目不依赖 LangGraph / LangChain，也不需要数据库。

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python >=3.11](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB)
![Tests: 536 passed](https://img.shields.io/badge/Tests-536_passed-2EA043)

## 它怎么工作的

1. **只读翻仓**：给模型提供 `file_read`、`code_search`、`file_find`、`file_read_diff` 四个只读工具，底层只调 `git show` / `git grep` / `git ls-tree` / `git diff`，不切分支，不执行任意 shell 命令。`.env`、私钥等敏感文件默认跳过。
2. **代码算行号**：不让模型自己报行号，只让它摘抄原代码片段，由 [resolver.py](src/review_agent/diff/resolver.py) 匹配出准确行号；Python 修改建议会顺手过一遍语法检查，有问题就降级成纯文本。
3. **分组与复核**：改动文件较多时先分组并发审查；每轮查出的问题会交给一个独立的 Critic 节点复核并去重，最多跑两遍，没有新问题就提前结束。

```mermaid
flowchart TD
  A["1. 读取 Diff 并跳过敏感文件"] --> B["2. 相关文件分组"]
  B --> C["3. Agent 只读翻仓排查问题"]
  C --> D["4. 代码片段反推行号与语法检查"]
  D --> E["5. Critic 复核并去重"]
  E -- "有新发现（再查一遍）" --> C
  E -- "无新发现（结束）" --> F["6. 输出到 CLI / GitHub / MCP"]
```

## 快速开始

需要 **Python >= 3.11**、**Git** 和 **[uv](https://docs.astral.sh/uv/)**。

```bash
git clone https://github.com/lixingmax/Code-Review-Agent.git
cd Code-Review-Agent
uv sync
cp .env.example .env
```

打开 `.env`，填上任意兼容 OpenAI 接口的模型配置：

```dotenv
LLM_API_KEY=sk-your-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=deepseek-chat
LLM_PROVIDER=openai_compat

# 只有发布 GitHub PR 评论或读取 PR 信息时才需要
GITHUB_TOKEN=ghp_your_token
```

## 三种用法

### 1. 本地命令行（`review-agent local`）

```bash
# 审查目标仓库里还没提交的改动（新建的文件需要先 git add）
uv run review-agent local --repo /path/to/your-repo --base HEAD

# 审查当前分支相对 main 的全部改动（不切分支，自动按 merge-base 对比）
uv run review-agent local --repo /path/to/your-repo --base origin/main --head HEAD --max-rounds 30

# 快速模式：只跑一遍、不走 Critic、不写日志
uv run review-agent local --repo . --base HEAD --max-review-passes 1 --max-rounds 12 --no-critic --no-trace
```

常用参数：`--max-rounds`（单组最大轮次，默认 `12`）、`--max-review-passes`（最多几遍，默认 `2`）、`--max-tokens-budget`（总 token 上限，`0` 为不限）、`--no-critic`、`--no-trace`、`--json-out report.json`。

### 2. 作为 MCP 服务供 Codex / Cursor / Claude Code 调用

安装一次之后，就可以在聊天里直接让它审查本机**其他任意 Git 仓库**，不会改动目标仓库里的任何文件。

提供两个只读工具：`review_local_diff(repo_path, base_ref="HEAD", head_ref=None)` 和 `review_pr(repo, pr_number, repo_path=".")`。

- **Codex**（`~/.codex/config.toml`）：
  ```toml
  [mcp_servers.review_agent]
  command = "<path/to/Code-Review-Agent>/.venv/Scripts/python.exe"  # macOS/Linux 用 .venv/bin/python
  args = ["-m", "review_agent.mcp.server"]
  cwd = "<path/to/Code-Review-Agent>"
  startup_timeout_sec = 20
  tool_timeout_sec = 600
  ```
- **Cursor / Claude Code 等客户端**（JSON）：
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

反过来，也可以在 `review_agent.toml` 里配置 `[mcp_servers.<name>]`，让审查 Agent 去调用外部只读 MCP 工具（参考 [review_agent.example.toml](review_agent.example.toml)）。

### 3. GitHub PR 评论与 Action

本地先预览效果（加 `--dry-run` 不会真的发评论）：

```bash
uv run review-agent github --repo owner/repo-name --pr 123 --workspace /path/to/local-clone --dry-run
```

想在提 PR 时自动跑，可以使用仓库里的 [.github/workflows/ai-review.yml](.github/workflows/ai-review.yml)（只检出 `base` 分支并只读拉取 PR 提交，不执行 PR 里的代码）。在仓库的 **Settings → Secrets and variables → Actions** 中配好：
- **Secrets**：`LLM_API_KEY`
- **Variables**：`LLM_BASE_URL`、`LLM_MODEL`

## 配置与日志

优先级：`CLI 参数` > `环境变量（REVIEW_AGENT_*）` > `.env` > `review_agent.toml` > `默认值`。完整字段见 [review_agent.example.toml](review_agent.example.toml)。

| 配置项 | 环境变量 | 默认值 | 作用 |
|---|---|---:|---|
| `max_rounds` | `REVIEW_AGENT_MAX_ROUNDS` | `12` | 单组单遍最多调几轮工具 |
| `max_review_passes` | `REVIEW_AGENT_MAX_REVIEW_PASSES` | `2` | 最多审几遍 |
| `max_tokens_budget` | `REVIEW_AGENT_MAX_TOKENS_BUDGET` | `0` | 总 token 上限（`0` 表示不限制） |
| `llm_timeout_seconds` | `REVIEW_AGENT_LLM_TIMEOUT_SECONDS` | `120.0` | 单次请求超时（秒） |
| `enable_critic` | `REVIEW_AGENT_ENABLE_CRITIC` | `true` | 是否开启 Critic 复核 |
| `enable_static_scan` | `REVIEW_AGENT_ENABLE_STATIC_SCAN` | `true` | 本机有 `ruff` / `bandit` 时顺手扫一遍 |
| `trace_enabled` | `REVIEW_AGENT_TRACE_ENABLED` | `true` | 是否保存运行日志 |
| `trace_dir` | `REVIEW_AGENT_TRACE_DIR` | `.review-agent/runs` | 日志目录（相对路径按当前 `cwd` 解析） |

**关于日志**：开启后日志会保存在运行目录（即命令所在目录或 MCP 配置里的 `cwd`）的 `.review-agent/runs/<run_id>/` 下，**不会写进被审查的项目**。不想留日志的话，命令行加 `--no-trace`，或在 `.env` 里写 `REVIEW_AGENT_TRACE_ENABLED=false` 即可。

## AACR-Bench v2 对比测试

在 [AACR-Bench v2](https://huggingface.co/datasets/Alibaba-Aone/aacr-bench) 抽取的 9 道 Python PR（`browser-use`、`ComfyUI`、`RAGFlow`、`Langflow`、`vLLM`）上，使用同一模型 `deepseek-v4.1-flash-max` 和官方 `file_semantic` 裁判 `glm-5.3-max` 测试了一次（原 10 题中有 1 题 `vllm@075f1b5` 在 120s 超时限制下未完成，未计入下表）：

| 工具（9 道 PR，同模型） | Precision | Recall | F1 | 总耗时 | 总 Token（输出） | 完成情况 |
|---|---:|---:|---:|---:|---:|---|
| `open-code-review`（`--max-tools 50`） | 40.9% (9/22) | 40.0% (10/25) | 40.4% | 6,225.7s | 7.90M (902k) | 8/9（1 题 partial） |
| `review-agent`（`--max-rounds 50`） | 47.8% (11/23) | 48.0% (12/25) | 47.9% | 7,939.8s | 9.91M (1.29M) | 9/9 |

这 9 题输出的 23 条评论全部匹配到了改动行内。

<details>
<summary>复现命令</summary>

```bash
# 生成冻结测试集
uv run python eval/run_aacr_eval.py --prepare-only --limit 10

# 运行审查
uv run python eval/run_aacr_eval.py --mode full --limit 10 --max-tokens-budget 0 --max-rounds 50 --max-review-passes 2

# 在 AACR-Bench 的 evaluation/ 目录下跑官方裁判
python -m pipeline run --stage eval --reviewer ocr \
  --dataset /abs/path/to/subset.jsonl \
  --results-dir /abs/path/to/predictions_dir
```

</details>

## 项目目录与测试

```text
src/review_agent/
├── cli.py / config.py / models.py / pipeline.py
├── diff/       # diff 解析、敏感文件过滤、行号反推、语法检查
├── tools/      # 只读 git 命令封装、ruff/bandit 扫描
├── llm/        # 模型网关、OpenAI 兼容适配、共享预算
├── prompts/    # 10 份 Markdown 提示词模板
├── agents/     # 分组、工具循环、上下文压缩、多遍调度、Critic、去重
├── tracing/    # 运行轨迹记录与终端进度打印
├── mcp/        # MCP Server 与 Client
└── github/     # GitHub PR 评论发布
```

本地跑静态检查和离线测试（不调真实 API，不连外网）：

```bash
uv run ruff check src tests
uv run pytest -q
```

## License

- 本项目代码采用 [MIT License](LICENSE)。
- `datasets/aacr-bench/` 下的基准测试数据来自 [AACR-Bench](https://huggingface.co/datasets/Alibaba-Aone/aacr-bench)（arXiv:2601.19494），沿用原项目的 Apache License 2.0，详见 [datasets/aacr-bench/NOTICE](datasets/aacr-bench/NOTICE)。
