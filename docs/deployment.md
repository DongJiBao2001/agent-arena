# Agent Arena 部署与首次使用

本教程从空目录开始，在 Windows 上安装 Arena 后端和 MCP 资源服务，然后用自己的模型跑一轮评测。先安装最小环境即可运行裸 API（Baseline），再按需要安装其他框架。

## 1. 准备 Windows 环境

- 安装 Git 和 64 位 Python 3.11，确认 `git --version` 与 `py -3.11 --version` 可运行。
- 准备一个 OpenAI 兼容的对话模型地址、模型 ID 和 API 密钥。运行报销题时，模型需要支持工具调用。向量模型可在之后添加。
- 仓库处于私有状态时，先由维护者授予读取权限，再克隆。

```powershell
git clone https://github.com/DongJiBao2001/agent-arena.git
Set-Location agent-arena
```

启动脚本和框架解释器路径采用 Windows 的 `Scripts\python.exe` 布局。下文命令都在仓库根目录执行。

## 2. 建立两个虚拟环境

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r deploy\requirements-platform.txt

py -3.11 -m venv .venv-crew
.\.venv-crew\Scripts\python.exe -m pip install -r deploy\requirements-mcp.txt

.\.venv\Scripts\python.exe -m pip check
.\.venv-crew\Scripts\python.exe -m pip check
```

`.venv` 运行网页、API 和 Baseline。`.venv-crew` 运行 MCP 服务，也可以按需追加 CrewAI。分别安装两份依赖，保留各自的 MCP SDK 版本。

## 3. 启动并检查服务

第一次启动建议开两个 PowerShell 窗口，便于看到报错。

```powershell
# 窗口 1
.\.venv-crew\Scripts\python.exe -B -X utf8 platform\mcp_server.py --port 8011
```

```powershell
# 窗口 2
.\.venv\Scripts\python.exe -B -X utf8 platform\server.py
```

```powershell
# 从另一个窗口检查
Invoke-RestMethod http://127.0.0.1:8010/api/frameworks
$init = @{
    jsonrpc = '2.0'; id = 1; method = 'initialize'
    params = @{
        protocolVersion = '2025-03-26'; capabilities = @{}
        clientInfo = @{ name = 'arena-check'; version = '1.0' }
    }
} | ConvertTo-Json -Depth 5 -Compress
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8011/mcp/ `
    -Headers @{ Accept = 'application/json, text/event-stream' } `
    -ContentType 'application/json' -Body $init
```

工作台会返回框架清单，MCP 会返回包含 `serverInfo` 的初始化结果。打开 [工作台](http://127.0.0.1:8010/) 或 [对比面板](http://127.0.0.1:8010/static/dashboard.html)。前台启动时，在两个窗口分别按 `Ctrl+C` 停止。之后也可以运行 `start.bat` 一键启动。

## 4. 添加模型并跑第一题

1. 打开「模型管理」，添加一个对话模型。填写 API 基础地址，例如 `https://api.example.com/v1`，以及供应商提供的模型 ID 和密钥。点「测试连接」。
2. 回工作台，选择该模型和 `Baseline (裸 API)`。先用一句简单任务确认返回结果，随后点击「加载报销示例」，运行带计算器和知识检索的任务。
3. 在结果里检查运行状态、答案断言和资源证据。打开运行历史，查看模型轮次、Token 和工具 Trace。
4. 如需语义检索，在「模型管理」再添加一个向量模型配置，测试 `/embeddings`，然后在共享资源或知识库检索预览中选用它。首次运行可以使用词法检索。

公网模型地址使用 HTTPS。管理员明确允许的本地模型服务，可在启动 Arena 的 PowerShell 中设置 `$env:ARENA_MODEL_TRUSTED_HOSTS = '127.0.0.1,localhost'`，再在页面填写对应的 HTTP 地址。模型配置绑定到当前浏览器会话，切换浏览器后需要重新添加。

## 5. 安装要对比的框架

框架目录名是执行器查找解释器的路径。对表里的独立环境，先执行 `py -3.11 -m venv <环境目录>`，再用 `<环境目录>\Scripts\python.exe -m pip install` 安装对应包。AgentScope 和 CrewAI 使用第 2 步的现有环境。

例如，只增加 smolagents 时执行以下命令，然后回到工作台勾选该框架。

```powershell
py -3.11 -m venv .venv-smol
.\.venv-smol\Scripts\python.exe -m pip install smolagents==1.26.0 openai==3.56.0 mcp==1.30.0 httpx==0.28.1
```

| 框架 | 环境目录 | 安装包 |
| --- | --- | --- |
| AgentScope | `.venv` | `agentscope==2.0.12` |
| CrewAI | `.venv-crew` | `crewai==1.15.43` |
| smolagents | `.venv-smol` | `smolagents==1.26.0 openai==3.56.0 mcp==1.30.0 httpx==0.28.1` |
| LangGraph | `.venv-lg` | `langgraph==1.2.23 langchain-openai==1.8.3 langchain-mcp-adapters==0.3.2 mcp==1.30.0 httpx==0.28.1` |
| PydanticAI | `.venv-pyd` | `pydantic-ai-slim[openai,mcp]==2.71.0 openai==3.56.0 mcp==2.3.0 httpx==0.28.1` |
| OpenAI Agents SDK | `.venv-oai` | `openai-agents==0.25.0 openai==3.56.0 mcp==1.30.0 httpx==0.28.1` |
| Google ADK | `.venv-adk` | `google-adk==2.15.0 litellm==1.110.1 mcp==2.3.0 httpx==0.28.1` |
| Microsoft Agent Framework | `.venv-maf` | `agent-framework-core==1.26.0 agent-framework-openai==1.18.2 agent-framework-orchestrations==1.4.2 mcp==2.3.0 httpx==0.28.1` |
| LlamaIndex | `.venv-llama` | `llama-index-core==0.14.26 llama-index-tools-mcp==0.7.0 llama-index-llms-openai-like==0.9.0 mcp==2.3.0 httpx==0.28.1` |
| openJiuwen | `.venv-jiuwen` | `openjiuwen==0.1.20.post3 openai==3.57.0 mcp==1.30.0 httpx==0.28.1` |

上述版本来自已有的 Windows 运行环境。安装后先对新框架单跑一题，再加入批量对比。MetaGPT 需要独立的 `.venv-meta` 及适配的上游依赖。DeepSeek Harness 需要 Node.js、`platform/dsh-runtime` 下的 npm 运行时和 Arena 的 `arena.patch.yml`。这两个适配器有额外准备步骤，首次部署可先选择上表已安装的框架。命令行默认尝试所有执行项，最小安装时附加 `--framework baseline`。

## 6. 本地数据与访问范围

- 默认模型配置和共享资源位于 `platform/resources/`，运行结果位于 `platform/results/`。可用绝对路径设置 `ARENA_RESOURCE_DIR` 与 `ARENA_RESULTS_DIR`。变更资源目录时，在两个服务窗口设置同一个 `ARENA_RESOURCE_DIR`。
- 需要迁移模型配置时，保留资源目录中的 `.model-encryption-key`，或者持续使用同一个 `ARENA_MODEL_ENCRYPTION_KEY`。请把密钥与运行数据放在代码仓库外并限制读取权限。
- 默认两个服务均监听 `127.0.0.1`。当前知识库、外部 MCP 和 Skill 资源是实例内共享的。提供给团队访问时，部署边界需要有身份验证、HTTPS 和限流，MCP 服务保持在应用侧可访问的地址。
- 若模型连通性测试失败，先核对基础地址、模型 ID、API 配额和可信主机配置。若框架启动失败，核对表中的虚拟环境目录和包版本。若资源列表为空，先检查 8011 的 MCP 服务和两个进程的资源目录设置。

资源接入、评测集格式和批量评测命令见 [项目 README](../README.md)。
