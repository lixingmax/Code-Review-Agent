# Code-Review-Agent

一个用 Python 写的 Git / GitHub PR 代码审查工具（命令行名 `review-agent`），思路参考了 [alibaba/open-code-review](https://github.com/alibaba/open-code-review) 和 [qodo-ai/pr-agent](https://github.com/qodo-ai/pr-agent)。

支持本地命令行、GitHub Action 和 MCP 三种使用方式。整个项目不依赖 LangGraph / LangChain，也不需要数据库。

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python >=3.11](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB)
![Tests: 559 passed](https://img.shields.io/badge/Tests-559_passed-2EA043)

## 它怎么工作的

1. **只读翻仓**：给模型提供 `file_read`、`code_search`、`file_find`、`file_read_diff` 四个只读工具，底层只调 `git show` / `git grep` / `git ls-tree` / `git diff`，不切分支，不执行任意 shell 命令。`.env`、私钥等敏感文件强制拦截；`README.md`、`docs/` 文档与 `test_*.py`、`tests/` 测试文件默认跳过（可配置放开）。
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
LLM_MODEL=deepseek-reasoner
# 可选：分组、写计划、压缩历史、Critic 复核专用的快模型（留空则复用 LLM_MODEL）
LLM_FAST_MODEL=deepseek-chat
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
| `llm_fast_model` | `LLM_FAST_MODEL` | `""` | 可选快模型（给分组、计划、压缩、Critic 用，留空则复用主模型） |
| `filters.skip_docs` | `REVIEW_AGENT_FILTERS__SKIP_DOCS` | `true` | 默认跳过 `README.md`、`*.md`、`docs/` 文档 |
| `filters.skip_tests` | `REVIEW_AGENT_FILTERS__SKIP_TESTS` | `true` | 默认跳过 `test_*.py`、`*_test.py`、`tests/` 测试文件 |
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

在 [AACR-Bench v2](https://huggingface.co/datasets/Alibaba-Aone/aacr-bench) 抽取的 9 道 Python PR（`browser-use`、`ComfyUI`、`RAGFlow`、`Langflow`、`vLLM`）上，使用同一模型 `deepseek-v4.1-flash-max` 和官方 `file_semantic` 裁判 `glm-5.3-max` 做了一次对比测试：

| 工具（9 道 PR，同模型） | Precision | Recall | F1 | 总耗时 | 总 Token（输出） | 完成情况 |
|---|---:|---:|---:|---:|---:|---|
| `open-code-review`（`--max-tools 50`） | 40.9% (9/22) | 40.0% (10/25) | 40.4% | 6,225.7s | 7.90M (902k) | 8/9（1 题 partial） |
| `review-agent`（`--max-rounds 50`） | 47.8% (11/23) | 48.0% (12/25) | 47.9% | 7,939.8s | 9.91M (1.29M) | 9/9 |

这 9 题输出的 23 条评论全部匹配到了改动行内。目前只测了 9 道 Python 题，样本量偏小、也没有覆盖多语言，这组数据仅作初步参考，还不够严谨。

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

## 开发过程中遇到的问题与解决思路

做这个项目时，最初的版本在真实开源 PR 上踩了不少坑，下面记录几个影响最大的实际问题和当时的改法：

1. **单轮对话越聊越长，后面容易漏看文件**
   一开始把一组文件丢进一个对话循环查到底。但 PR 稍微复杂一点，上下文涨到十来万 token 后，模型容易被前面某个局部线索带偏，后面的文件草草扫一眼就结束了。
   后来拆成了多遍审查（`session.py`）：第一遍结束先做行号定位、Critic 复核和去重；如果有新发现且没到遍数上限，就新开一段干净对话，只把“已确认问题清单”带过去查漏，没有新发现就直接停。

2. **按 Diff 行数切分预算，导致关键收尾被掐断**
   早期把总 token 预算按改动行数静态分给每个分组，Critic 复核也走同一道预算检查。结果改了十几行但调用方很多的文件只分到很少预算，刚查两步就停了；前面把预算用光后，后面的 Critic 复核甚至会直接被跳过。
   后来改成所有分组共用一个全局预算池（默认 `0` 不设硬上限，靠轮次和窗口压缩控制），同时给 Critic 和最终提交留出豁免通道，确保收尾阶段不会被预算拦掉。

3. **把思考过程算进上下文长度，触发误压缩死循环**
   接带 `reasoning_content` 的推理模型时，一开始估算上下文大小把历史轮的思考过程也加进去了。实际上多轮请求并不会把旧轮思考内容再发给接口，导致真实上下文只占 20% 出头，程序就以为快满 70%，反复把刚读过的代码压缩掉，模型只能原地重复读同一个文件。
   修复方式是在估算请求长度和生成压缩摘要时剔除历史思考内容，同时压缩时改为按窗口比例（40%）保留最近的完整几轮，不再粗暴只留最后两轮。

4. **直接拿 PR 的 `base` 提交对比，拉出一堆主干无关改动**
   早期直接拿传入的 `base` 作为旧版本基线算 Diff。但真实开源仓库的 PR 分支经常落后 `main` 很多个提交，一个只改了十几行的 PR 会拖出几百个无关主干文件，白白跑完几十轮。
   后来在只读 Git 工具里加上了 `git merge-base <base> <head>`，Diff 和旧侧文件读取统一以共同祖先为准，这类 PR 直接从跑几百秒降到二十多秒。

5. **提示词写得太苛刻，模型迟迟不肯结束**
   早期为了少漏报，在提示词里写了很多“没查透不能下结论”的约束和很长的检查项，分组提示词也写得很简陋。结果模型明明已经查完，也会一直翻代码拖到轮次上限，还容易把相关文件拆得太碎。
   参考 `open-code-review` 后，把提示词改得更克制（优先保证准确率，没新发现立刻调用 `task_done`），并给分组补上了明确的归类标准。调整后耗时和 token 都明显下降，也没有再撞轮次上限。

6. **长提示词原本直接写在 Python 文件里，不好维护**
   最开始把几个角色的长提示词写成 `.py` 里的多行字符串，改一句提示词的 diff 全混在业务逻辑里，跑评测时也很难一眼对应哪次结果用了哪版提示词。
   后来把全部 10 份提示词拆成 `src/review_agent/prompts/*.md` 随包打包，用 `string.Template` 做单次替换（避免 Diff 里的 `$var` 或 `{}` 引发误解析），启动时顺手算好 SHA256 写进运行日志。

7. **进度提示“帮倒忙” + 辅助环节共用慢速思考模型**
   之前默认把文档和测试文件一起送进审查，节奏器还会在每轮末尾催促“还有哪些文件没调工具读过”——但新建文件和小改动的全部代码早就在开头的 Diff 里给了模型，催促反而逼着模型反复切碎重读；同时分组、写计划、压缩和 Critic 全和主审共用深度思考模型，每次打杂都要干等几十秒。
   后来改成默认跳过文档和测试文件（可开关）、去掉未读文件催促（平时静默，只在临近轮数/预算上限或连续空搜时刹车）并补上重复搜索拦截；同时新增可选 `LLM_FAST_MODEL` 把四个辅助环节切给快模型，并提高 `PLAN_TASK` 触发门槛、只看本组改动。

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

## 后续计划

- **扩大评测规模**：目前 9 道 Python PR 样本太少，后续计划在更大规模、多语言的公开 PR 集上补跑更严谨的评测。
- **审查过程可视化**：基于现有的 `events.jsonl` 和实时回调，做一个轻量 Web 看板，直观看到 Agent 每轮在翻什么文件、怎么定位到问题。
- **减少第二遍重复读取**：把第一遍已经查过的文件清单传给第二遍，并收紧第二遍的轮次上限，减少没有新问题时的重复消耗。
- **更精准的只读符号跳转**：增加轻量的定义/引用跳转工具，减少纯文本搜索来回翻文件的轮次。
- **多厂商统一思考档位控制**：目前已经支持用 `LLM_MODEL` / `LLM_FAST_MODEL` 两个模型名区分主审与辅助环节；后续计划在 `LLMProviderFactory` 和适配器层补上统一的思考档位参数（如不思考/轻思考/深思考），由各厂商适配器翻译成各自私有参数，并在网关层遇到不支持该参数的端点（HTTP 400/422）时自动降级重试。

## License

- 本项目代码采用 [MIT License](LICENSE)。
- `datasets/aacr-bench/` 下的基准测试数据来自 [AACR-Bench](https://huggingface.co/datasets/Alibaba-Aone/aacr-bench)（arXiv:2601.19494），沿用原项目的 Apache License 2.0，详见 [datasets/aacr-bench/NOTICE](datasets/aacr-bench/NOTICE)。
