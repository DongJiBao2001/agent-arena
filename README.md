# Agent Arena — 多框架智能体对比平台

![Agent Arena 项目海报，展示参评框架和评测维度](docs/images/agent-arena-poster.png)

12 个智能体框架和 1 个裸 API 对照组，共享提示词、工具、Skill 和知识库资源，
统一 trace 与对比面板。

## 快速启动

第一次安装请按 [Windows 部署与首次使用](docs/deployment.md) 创建两个虚拟环境、安装依赖并验证服务。

运行 `start.bat` 启动两个服务。打开网页的「模型管理」，选择对话模型或向量模型，填写
OpenAI 兼容 API 的基础地址、模型 ID 和 Bearer API 密钥。对话模型访问 `/chat/completions`，
向量模型访问 `/embeddings`，可点击「测试连接」发起实际请求并查看向量维度。

| 服务 | 地址 | 使用的 venv |
|---|---|---|
| 对比平台 | http://127.0.0.1:8010 | `.venv` |
| MCP 资源服务器 | http://127.0.0.1:8011/mcp | `.venv-crew` |

- 对比页：http://127.0.0.1:8010
- 模型管理：http://127.0.0.1:8010/#models
- 统一对比面板：http://127.0.0.1:8010/static/dashboard.html

停止服务：双击 `stop.bat`（按端口 8010 / 8011 结束进程）。

> 两个服务必须用**不同的 venv**：mcp 库版本要求不同，`.venv` 与 `.venv-crew` 不可互换。

手动启动等价命令：

```bat
.venv-crew\Scripts\python.exe platform\mcp_server.py --port 8011
.venv\Scripts\python.exe platform\server.py
```

## 目录结构

```
platform/
  server.py          后端 API（8010）
  mcp_server.py      MCP 资源服务器（8011），支持 ?tools=&skills=&kb= 按任务过滤
  middleware.py      共享中间件链 + TracedTransport（trace / 上下文 / 记忆 / 预算 / 429）
  capabilities.py    工具 / skill / 知识库注册表
  embedder.py        OpenAI 兼容向量模型接入
  memory_store.py    跨会话记忆中央库
  runners/           12 个框架执行器、裸 API 对照组和共享 Runner 协议
  static/            index.html（对比页）、dashboard.html（统一面板）
  custom_tools/      放一个 .py 定义 TOOL={description,parameters,fn} 即自动注册
  skills/            <name>/SKILL.md 目录，放入即被发现
  knowledge/         知识库 JSON
  results/           历次对比记录（含完整 trace）
  dsh-runtime/       dsh 的 Node 运行时与 node_modules
.venv*               11 个隔离虚拟环境（避免框架间依赖冲突）
```

## 资源接入的两种模式

前端「原生挂载模式」复选框控制：

- **原生挂载**是工作台默认选择。11 个框架通过 MCP 接入工具和知识检索，框架负责调用循环。
  Skill 根据框架能力使用原生目录，或通过目录提示和 `load_skill` 按需读取。
- **出口注入**由中央工具循环执行，知识证据在模型调用前检索。裸 API 和 MetaGPT
  使用这条路径。关闭原生挂载可让其他执行项走同一条路径做对照。

新增工具放在 `platform/custom_tools/`，新增 Skill 放在 `platform/skills/<name>/SKILL.md`。
工作台刷新后可选择新资源。任务的 MCP 地址携带选中的资源范围。仅选择 Skill 或知识库时，
工具列表只显示对应的读取或检索工具。

## 报销评测

在工作台点「加载报销示例」填入固定任务、提示词和资源，选择框架和模型后运行。面板分别统计
运行成功、答案断言通过和资源证据。答案断言检查金额、政策上限和报销结论。资源证据检查计算器
调用与知识检索，出口注入模式以注入的知识库证据计入。点击历史条目可以原位展开或收起 Trace。

Trace 按模型轮次和网关尝试计数，重试计入网关尝试。Token 来自网关回包，用量只报告一部分时
显示报告覆盖率。工具请求、已记录执行、仅有框架回传、框架收尾、跳过的工具和知识库预检索
分别统计。DeepSeek Harness 的本地工具耗时取会话日志中的调度至结果提交区间。LLM 外耗时用
总耗时减去模型请求区间的并集，重叠的请求只扣一次。时间线使用实际记录的起止时间，缺失的
工具耗时显示为「未计时」。流式 SDK 接收由完整回包重组的 SSE。面板可按计量口径、实际挂载
模式、评测用例和运行配置筛选。历史记录保留原计量口径。

离线回归命令为 `.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v`。

### 命令行评测

指定自己的 OpenAI 兼容 API 基础地址和模型 ID。服务需要 Bearer 鉴权时，通过环境变量
`ARENA_BENCHMARK_MODEL_KEY` 提供 API 密钥。工具类用例需要模型支持工具调用。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 run_benchmark.py --model-base-url https://api.example.com/v1 --model-id my-chat-model
```

默认运行全量报销评测。结果保存在 `platform/results/`，可在网页的运行历史中查看。

| 参数 | 评测内容 |
|---|---|
| `--compare-maf-magentic` | 比较 MAF 单 Agent 与 Magentic 动态编排 |
| `--framework maf_workflow` | 单独运行 MAF 固定并行图 |
| `--compare-maf-audit` | 比较批量差旅审计的单 Agent、串行图和并行图 |
| `--compare-suite` | 让 13 个执行项依次运行抽取、知识库、多工具和批量审计四类任务 |
| `--suite-case intake\|leave\|chain\|audit` | 单独运行一类任务 |

## 工作台资源与自定义评测

- **外部 MCP**。在「资源管理」填写 Streamable HTTP 端点，Arena 网关连接并发现工具。服务可使用
  无认证或 Bearer。Bearer 配置引用 MCP 服务进程中的 `ARENA_MCP_TOKEN_*` 环境变量。
  公网端点使用 HTTPS。内网或本地端点需要在 MCP 服务进程的
  `ARENA_MCP_TRUSTED_HOSTS` 中列出可信主机名或 IP，多个用逗号分隔。工具可在工作台逐个选择。
  原生挂载走 Arena MCP，出口注入走中央工具循环。评测宜使用只读或隔离的工具，一个批次会重复调用。
- **Skill**。上传带 `name` 和 `description` 的 `SKILL.md`，名称唯一。安装后可在工作台选用，
  正文按需加载。当前安装范围是单个 Markdown 文件，附带脚本和引用文件的 Skill 包需要额外的资源和执行管理。
- **知识库**。创建后可上传 TXT / Markdown 或粘贴文本。检索预览和工作台「共享资源」可分别选择
  已保存的向量模型或「仅词法检索」。评测批次沿用工作台的选择。原生框架调用检索工具，裸 API 和
  MetaGPT 使用预检索注入。向量服务不可用时回退词法检索。
- **评测集**。上传 UTF-8 JSON 数组、含 `cases` 数组的 JSON 对象或 JSONL，每条包含唯一
  `id`、`task` 和 `expected`。判分支持 `exact`（去掉首尾空白后匹配）、
  `contains`（必须包含所有字符串）、`json`（完整结构对比，接受 JSON 代码围栏）及
  `tools`（带执行 ID 的成功工具调用）。`knowledge_sources` 接受 `知识库名称 / 文档标题` 列表，
  检查检索服务实际返回的文档版本。可组合多个条件。外部工具用目录显示的引用名。
  标准答案留在评测服务端。模型收到任务、系统提示词和已选资源配置。

上传用例可用 `tool_evidence` 对参数、输出、执行次数和依赖顺序判分。`arguments` 和 `result` 可省略，
`count` 默认 1，`after` 引用同一用例内前面的检查 ID。下面的例子要求第二次计算发生在第一次完成后。

```json
{
  "id": "two-calculations",
  "task": "先用 calculator 计算 2+3，得到结果后再用 calculator 计算 5*2。只回答最后的数字。",
  "expected": {
    "exact": "10",
    "tool_evidence": [
      {"id": "sum", "tool": "calculator", "arguments": {"expression": "2+3"}, "result": "5"},
      {"id": "double", "tool": "calculator", "arguments": {"expression": "5*2"}, "result": "10", "after": ["sum"]}
    ]
  }
}
```

### 配对评测

从工作台选好对话模型、可选的向量模型、框架、资源和系统提示词，再到「评测集」运行。
展开「配对评测与重复次数」后可选择框架自主执行、当前 Arena 集成或 Arena 工具循环。
框架自主执行使用相同 MCP 资源。基线和 MetaGPT 使用 Arena 工具循环。每条结果同时记录实际执行方式、
SDK 版本、工具循环归属及知识和 Skill 挂载方式。资源无法证实时显示「挂载待验证」。

批次固定开启 Trace 并隔离运行状态。同一题的对照项串行执行，每轮轮换先后顺序。
预热单独记录。进入每个区组前后检查代码及资源版本，发现变化会保留旧结果并停止新样本。
分析面板可按评测批次筛选。跨组总览显示成功运行的耗时与用量，优先使用当前计量口径。
选择可比样本组可查看同一模型、任务、执行方式、资源版本和评测口径下的端到端 P50/P90。
配对差值仅纳入同一轮同时通过的两端。累计 10 对后给出 bootstrap 区间。
端到端时间覆盖独立运行器进程的启动和退出。运行器耗时、模型占用、网关次数、工具请求与执行可在 Trace 中逐项查看。
当前模型响应经完整回包返回，真实首 Token 时间显示为未采集。

以下命令对 smolagents、openJiuwen 和 LangGraph 运行四类任务的八个变体。默认每题预热一次、正式重复 10 次。
可用 `--paired-case` 选定题目，或用 `--repetitions` 将正式次数设为 1 到 20。
命令行内置套题使用词法检索。需要向量模型时，可通过网页评测集选择向量模型。

```powershell
.venv\Scripts\python.exe -B -X utf8 run_benchmark.py --paired-suite --model-base-url https://api.example.com/v1 --model-id my-chat-model
.venv\Scripts\python.exe -B -X utf8 tests\run_paired_fixture.py --repetitions 3
```

第二条命令用固定模型响应、真实框架进程和本地 MCP 验证归因与计数。结果单独标记为固定响应。
每批最多上传 50 条用例和 1 MB 文件。批次进度和逐题结果保存在本地，服务重启后可查看部分结果。

样例验证包含公网 Microsoft Learn 文档查询、知识库检索与跨文档计算、结构化抽取与无工具计算。
启动 Arena 后可复跑以下命令。脚本使用独立浏览器会话机制，可通过环境变量
`ARENA_BENCHMARK_MODEL_KEY` 提供 API 密钥。默认使用所有框架。可用 `--only knowledge` 只跑一套，
或用 `--framework llamaindex` 指定框架。公网代理若给 `learn.microsoft.com` 返回虚拟内网地址，
在启动 MCP 服务前将该主机名加入 `ARENA_MCP_TRUSTED_HOSTS`。

```powershell
.venv\Scripts\python.exe -B -X utf8 tests\run_resource_benchmarks.py --model-base-url https://api.example.com/v1 --model-id my-chat-model
```

### 模型配置与对外部署

模型配置和网页新建的评测集、运行记录、Trace 及记忆按浏览器会话隔离。模型密钥加密保存，
框架使用临时中转令牌。换浏览器或清除站点 Cookie 后，需要重新添加模型。公网模型地址要求
HTTPS。自建内网服务或代理 DNS 返回虚拟内网地址时，管理员可显式设置 `ARENA_MODEL_TRUSTED_HOSTS`
（逗号分隔），只允许可信主机。模型转发只向经核验的地址发请求，拒绝重定向。

选择向量模型后，Arena 把查询和未缓存的文档片段发送给该配置的服务。原生 MCP 检索与预检索注入
通过 Arena 服务统一执行。缓存按向量模型配置、维度和文档内容隔离。两个服务默认在
`http://127.0.0.1:8010` 访问运行中的检索接口，使用不同端口时为两个进程设置
`ARENA_KNOWLEDGE_URL` 指向 Arena。

对外部署时，为 `ARENA_MODEL_ENCRYPTION_KEY` 配置长期 Fernet 密钥并限制其读取权限，
启用 HTTPS，配置独立的 `ARENA_RESOURCE_DIR` 与 `ARENA_RESULTS_DIR`，并设
`ARENA_SHOW_LEGACY_RECORDS=0` 隐藏旧的共享记录。知识库、MCP 和 Skill 目录当前为共享资源，
适合在受控环境运行。面向公网用户时应为这些资源增加账号级权限，并在入口配置限流。

## 本地环境与数据

仓库包含源码、测试和内置示例。模型配置、密钥、评测结果、用户文档、用户安装的 Skill 和
向量缓存都由本地实例管理。新检出需要重建 Python 3.11 虚拟环境。两个服务的解释器
由 `start.bat` 指定，各执行项的解释器和入口可在 `platform/server.py` 查看。

## 开源许可

本项目采用 [MIT 许可证](LICENSE)。第三方组件说明见 [NOTICE](NOTICE)，源码版权头和检查范围见
[版权与开源许可 SPEC](docs/specs/copyright-compliance.md)。
