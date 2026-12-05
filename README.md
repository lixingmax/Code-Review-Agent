# review-agent

轻量的 Python 代码审查 Agent：审本地 Git 改动、在 GitHub PR 留言，也可作为 MCP 工具供 Codex 调用。
Python >= 3.11，使用 uv 管理项目环境；配置支持 OpenAI 兼容模型接口。

```mermaid
flowchart LR
  A[CLI / GitHub Action / Codex MCP] --> B[Diff 解析、敏感路径过滤、静态线索]
  B --> C[Planner 分组]
  C --> D[Reviewer 只读探索]
  D --> E[确定性行号定位、Python 建议检查]
  E --> F[独立 Critic 与重叠去重]
  F --> G[报告 / GitHub 评论 / 评测导出]
```

## 为什么这样做

- Agent 循环由 Python 明确控制，限制轮数、上下文、预算与工具失败次数。
- Git 只读对象访问，不 checkout 或执行不可信 PR 代码；敏感路径强制拦截。
- 模型摘抄代码，程序确定行号；Python 建议经过 compile 和未绑定名称检查。
- Critic 独立复核，保留删除理由，报告可以追溯。
- LLM 网关隔离 SDK，统一重试、模型选择与用量；离线测试使用 Fake/Mock。
- GitHub 发布前检查 Hunk，422 时降级，总结原地更新，减少重复留言。

## 本地开始

```powershell
cd D:/cc_playground/code-review
uv sync
Copy-Item .env.example .env
# 编辑 .env，填写 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL
uv run pytest
uv run review-agent local --repo D:/your/repo --base HEAD
# 两个提交之间的改动：
uv run review-agent local --repo D:/your/repo --base BASE_SHA --head HEAD_SHA --json-out eval/outputs/report.json
```

本地模式审查已跟踪文件的差异；新文件需要先 git add 才会进入 Diff。
`.env` 和 `eval/outputs/` 已忽略，输入测试集 `datasets/` 保留在版本控制中。

## GitHub Action

工作流位于 `.github/workflows/ai-review.yml`，在 opened/synchronize 事件触发。
在仓库 Actions Secrets 配置 `LLM_API_KEY`，Variables 配置 `LLM_BASE_URL` 和 `LLM_MODEL`。
`GITHUB_TOKEN` 由 Action 提供，权限为 contents:read、pull-requests:write。
工作流安装可信 base 提交的程序，仅 fetch PR 对象，因此先将审查器合入目标分支。

本地调试需先 fetch 对应 base/head 对象，再运行：

```powershell
uv run review-agent github --repo owner/name --pr 123 --workspace D:/your/repo --dry-run
```

去掉 `--dry-run` 才发布评论；dry-run 仍会调用模型并读取 GitHub 元数据。
当前不会自动批准、拒绝或解决旧审查讨论。

## Codex MCP

将以下片段合并到 Codex 的个人 `config.toml`，然后重新连接服务：

```toml
[mcp_servers.review_agent]
command = "D:/cc_playground/code-review/.venv/Scripts/python.exe"
args = ["-m", "review_agent.mcp.server"]
cwd = "D:/cc_playground/code-review"
startup_timeout_sec = 20
tool_timeout_sec = 600
```

在 Codex 中说：“调用 review_agent 的 review_local_diff 审查我的仓库。”
先传 base_ref=HEAD、head_ref=HEAD 可零模型调用验证连接。
完整配置、Issue 工具示例和 PR 工具限制见 [Codex MCP 说明](docs/CODEX_MCP.md)。

## AACR-Bench v2 Python 评测

比较 baseline（只看清洗后 Diff，单次完成）与 full（完整流水线），使用相同评审模型。
复用官方 file_semantic 裁判，不以字符串匹配替代语义评分。
原始 v2 共 20 个 Python PR；默认按仓库轮流抽取、URL 排序，冻结 10 个，覆盖五个项目。
GT 仅提供给官方裁判，绝不放进评审模型输入。GT 来自数据集标注，不代表无争议的真实缺陷。

第一步，仅生成固定样本，不联网、不消耗 API：

```powershell
uv run python eval/run_aacr_eval.py --prepare-only --limit 10
```

生成 `eval/outputs/python_v2.jsonl` 与 `.meta.json`，后者按 GT 索引记录 Diff/File/Repo 分类。
默认读仓库内的 `datasets/aacr-bench/v2/positive_samples.json`；也可用 `--input` 指向原始参考副本。
固定文件存在时禁止换样本；如需 20 个，使用新的 `--subset` 和 `--output`。

第二步，运行两组评审（会下载仓库对象并消耗模型 API）：

```powershell
uv run python eval/run_aacr_eval.py --mode baseline --limit 10
uv run python eval/run_aacr_eval.py --mode full --limit 10
```

默认每 PR 200000 Token、12 轮；两组均可传 `--max-tokens-budget`、`--max-rounds`。
预算是每个样本的上限，裁判成本另计。先用独立路径与 `--limit 1` 小规模确认接口。
命令失败时检查 `.error.json` 和 `.report.json`；成功结果可缓存复用，失败项重新运行。
缓存仓库只 fetch 提交，不 checkout、不执行代码；网络失败不会被导出为无问题结果。
每组 `manifest.json` 固定模型、过滤设置及样本哈希；修改设置需换输出目录。
基线 Diff 超上下文时明确报错，不静默截掉半份 PR；可对两组统一提高 context_window。

第三步，配置官方裁判并分别评分：

```powershell
# 从可信渠道设置裁判变量，不把密钥提交到仓库。
$env:JUDGE_API_KEY = "你的裁判密钥"
$env:JUDGE_BASE_URL = "你的裁判接口地址"
$env:JUDGE_MODEL = "你的裁判模型"
$env:JUDGE_USE_MOCK = "false"
cd D:/cc_playground/code-review/开源方案参考/aacr-bench/evaluation
# 使用项目环境执行官方评测模块，不修改参考源码。
D:/cc_playground/code-review/.venv/Scripts/python.exe -m pipeline run --stage eval --reviewer ocr --dataset D:/cc_playground/code-review/eval/outputs/python_v2.jsonl --results-dir D:/cc_playground/code-review/eval/outputs/comparison/baseline
D:/cc_playground/code-review/.venv/Scripts/python.exe -m pipeline run --stage eval --reviewer ocr --dataset D:/cc_playground/code-review/eval/outputs/python_v2.jsonl --results-dir D:/cc_playground/code-review/eval/outputs/comparison/full
```

官方环境依赖见其 requirements.txt；如当前环境缺依赖，在单独官方评测环境安装，不覆盖项目锁定依赖。
**先检查 judge.py 中 extra_body 的 chat_template_kwargs 是否被裁判接口支持。**
缺少密钥会自动进入 Mock，不能用于效果结论；`judge_reason` 中出现“评估过程出错”同样无效。
两组使用同一个裁判模型、相同参数；官方当前请求使用 temperature=0。

第四步，将命令打印的两个 `metrics_ocr_时间戳.json` 文件交给汇总脚本：

```powershell
cd D:/cc_playground/code-review
uv run python eval/summarize_results.py --baseline eval/outputs/comparison/baseline/metrics_ocr_实际时间戳.json --full eval/outputs/comparison/full/metrics_ocr_实际时间戳.json --sidecar eval/outputs/python_v2.meta.json
```

汇总要求两组样本完整一致；按官方 GT 覆盖计算 Recall，重复命中同一 GT 不重复增加 Precision 分子。
Token 和耗时是评审阶段，不含裁判成本，耗时不含仓库下载；分类无样本显示 N/A。

| 模式 | Precision | Recall | Balanced F1 | Diff/File/Repo 召回 | Token | 平均耗时 |
|---|---|---|---|---|---|---|
| baseline | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 |
| full | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 |

以上未填写数字，需完成真实双组评审和有效裁判后填写；离线测试通过不等于效果评分完成。
典型 Case 留待实测后选择：完整系统额外发现的问题、Critic 删除的误报，均应附源码证据。
