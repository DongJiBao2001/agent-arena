# Agent Arena — 多框架智能体对比平台

12 个智能体框架和 1 个裸 API 对照组，共享提示词、工具、Skill 和知识库资源，
统一 trace 与对比面板。

## 快速启动

运行 `start.bat` 启动两个服务。打开网页的「模型管理」，填写 OpenAI 兼容 Chat Completions
的 API 地址、模型 ID 和 Bearer API 密钥，再在工作台选择已保存的配置。可点击「测试连接」发起一次
实际模型请求。工作台启动时不会读取 Nexent 或进程的共享模型凭据。如需向量检索，服务端可另设
`SILICONFLOW_API_KEY`，未配置时使用词法检索。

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
  embedder.py        硅基流动 BAAI/bge-m3 向量检索（纯 API，无本地模型）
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
调用与知识检索，出口注入模式以注入的知识库证据计入。打开 Trace 可查看执行详情。

新版 Trace 的「LLM 调用」计每轮请求，「网关请求」还计入重试。Token 从网关回包汇总，
用量缺失显示为未知。等待重试和工具执行计入 LLM 外耗时。流式 SDK 目前接收由完整回包
重组的 SSE。面板可按计量口径、实际挂载模式、评测用例和运行配置筛选。早期运行保留历史
口径，部分配置或工具证据需要根据历史字段推断。

离线回归命令为 `.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v`。

### 使用本机 Nexent 保存的模型

本机 Docker 版 Nexent 可以通过独立命令行脚本运行全量报销评测。
把下面的 `1` 换成 Nexent 中的模型 ID。运行器需支持 HTTPS、Bearer 鉴权和
OpenAI Chat Completions 工具调用。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 run_nexent_benchmark.py --model-id 1
```

命令从本机 Nexent Runtime 读取已保存的模型地址和凭据，启动本次评测专用的本地
转发器和 MCP 服务。框架使用临时令牌。结果写入 `platform/results/`，记录 Nexent 模型
ID 和配置版本。网页可在历史记录中查看该批次。可用 `--container` 指定 Nexent Runtime 容器。

同批比较 MAF 单 Agent 与 Magentic 时，追加 `--compare-maf-magentic`。Magentic 使用同一个模型
驱动管理 Agent、计算专家和政策检索专家。Trace 会记录各角色的网关调用及编排事件。
单独运行固定并行图时，追加 `--framework maf_workflow`。计算和政策检索分支并发推进，
汇合后调用模型生成结论，结果中的 `steps` 保存各节点的起止时间。

运行批量差旅审计时，追加 `--compare-maf-audit`。该用例使用三份各 12 条的合成数据，
分别核对金额、识别政策例外、查重发票。串行图和并行图使用相同的三个分支提示词，
以确定性 JSON 合并结果。三个模式依次执行，每个模式测两次，第二次反转执行顺序。

使用 `--compare-suite` 可让原有 13 个执行项依次完成四类任务：结构化信息抽取、知识库规则推断、
多工具链式计算和多规则批量审计。也可以用 `--suite-case intake|leave|chain|audit` 只跑一类。
结果分别记录答案校验和工具证据，模型与用量口径保持一致。

## 工作台资源与自定义评测

- **外部 MCP**。在「资源管理」填写 Streamable HTTP 端点，Arena 网关连接并发现工具。服务可使用
  无认证或 Bearer。Bearer 配置引用 MCP 服务进程中的 `ARENA_MCP_TOKEN_*` 环境变量。
  公网端点使用 HTTPS。内网或本地端点需要在 MCP 服务进程的
  `ARENA_MCP_TRUSTED_HOSTS` 中列出可信主机名或 IP，多个用逗号分隔。工具可在工作台逐个选择。
  原生挂载走 Arena MCP，出口注入走中央工具循环。评测宜使用只读或隔离的工具，一个批次会重复调用。
- **Skill**。上传带 `name` 和 `description` 的 `SKILL.md`，名称唯一。安装后可在工作台选用，
  正文按需加载。当前安装范围是单个 Markdown 文件，附带脚本和引用文件的 Skill 包需要额外的资源和执行管理。
- **知识库**。创建后可上传 TXT / Markdown 或粘贴文本，保存后可以预览检索。原生框架调用检索工具，
  裸 API 和 MetaGPT 使用预检索注入。配置 Embedding 时走混合检索，服务不可用时回退词法检索。
- **评测集**。上传 UTF-8 JSON 数组、含 `cases` 数组的 JSON 对象或 JSONL，每条包含唯一
  `id`、`task` 和 `expected`。判分支持 `exact`（去掉首尾空白后匹配）、
  `contains`（必须包含所有字符串）、`json`（完整结构对比，接受 JSON 代码围栏）及
  `tools`（Trace 中的成功工具调用）。`knowledge_sources` 接受 `知识库名称 / 文档标题` 列表，
  检查命中片段是否真实出现在检索工具结果或预检索注入中。可组合多个条件。外部工具用目录显示的引用名。
  标准答案留在评测服务端。模型收到任务、系统提示词和已选资源配置。

从工作台选好模型、框架、资源和系统提示词，再到「评测集」运行。每批最多 50 条与 1 MB，
各题依次运行，每题复用通用框架运行器和 Trace。批次固定开启追踪并隔离题间记忆。
使用外部服务或编辑知识库时，请确认实验期间的资源版本一致。页面按框架汇总通过数、耗时、
Token 与调用次数，缺失指标显示样本数。批次进度和逐题结果按本地文件保存，进程重启导致的
中断可在批次页查看部分结果和重新运行。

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

对外部署时，为 `ARENA_MODEL_ENCRYPTION_KEY` 配置长期 Fernet 密钥并限制其读取权限，
启用 HTTPS，配置独立的 `ARENA_RESOURCE_DIR` 与 `ARENA_RESULTS_DIR`，并设
`ARENA_SHOW_LEGACY_RECORDS=0` 隐藏旧的共享记录。知识库、MCP 和 Skill 目录当前为共享资源，
适合在受控环境运行。面向公网用户时应为这些资源增加账号级权限，并在入口配置限流。

当前服务面向本地单用户。若把它集成进 Nexent 多租户环境，建议将 Arena 的注册表替换成 Nexent
资源 ID，复用租户权限、密钥托管、知识库检索和审计。评测批次由独立队列保存每次运行的
模型版本、资源版本和评分规则，以支持复跑与横向比较。

## 本地环境与数据

仓库包含源码、测试和内置示例。模型配置、密钥、评测结果、用户文档、用户安装的 Skill 和
向量缓存都由本地实例管理。新检出需要重建 Python 3.11 虚拟环境。两个服务的解释器
由 `start.bat` 指定，各执行项的解释器和入口可在 `platform/server.py` 查看。
