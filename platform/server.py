# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Agent framework comparison platform.

Same task + same model -> run across frameworks in isolated venvs,
compare answer / latency / tokens side by side.
"""
import asyncio
import hashlib
import json
import os
import re
import time
import uuid
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from cryptography.fernet import InvalidToken

import datasets
import experiments
import external_mcp
import knowledge_access
import model_profiles
from evaluation import REIMBURSEMENT_CASE, REIMBURSEMENT_TASK, evaluate, run_ok
from model_relay import model_relay
from trace_timing import MEASUREMENT, is_model_step, summarize_trace
from settings import gateway_config

ROOT = Path(__file__).resolve().parent.parent
RUNNERS = ROOT / "platform" / "runners"
RESULTS = Path(os.getenv("ARENA_RESULTS_DIR") or ROOT / "platform" / "results")
RESULTS.mkdir(parents=True, exist_ok=True)

FRAMEWORKS = {
    "baseline": {
        "label": "Baseline (裸 API)",
        "mechanism_tags": ["中央工具循环"],
        "python": str(ROOT / ".venv" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "baseline.py"),
        "desc": "无框架，直接调 OpenAI 兼容接口，作为对照组",
    },
    "agentscope": {
        "label": "AgentScope 2.0",
        "mechanism_tags": ["ReAct 式工具循环"],
        "python": str(ROOT / ".venv" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "agentscope_runner.py"),
        "desc": "阿里开源，Agent + Toolkit 抽象",
    },
    "langgraph": {
        "label": "LangGraph 1.x",
        "mechanism_tags": ["预构建状态图", "ReAct 式工具循环"],
        "python": str(ROOT / ".venv-lg" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "langgraph_runner.py"),
        "desc": "LangChain 生态，图状态机 ReAct 编排",
    },
    "crewai": {
        "label": "CrewAI 1.x",
        "mechanism_tags": ["顺序任务编排", "任务内工具循环"],
        "python": str(ROOT / ".venv-crew" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "crewai_runner.py"),
        "desc": "角色化团队抽象，单 Agent 单 Task Crew",
    },
    "smolagents": {
        "label": "smolagents 1.x",
        "mechanism_tags": ["ReAct 式工具循环"],
        "python": str(ROOT / ".venv-smol" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "smolagents_runner.py"),
        "desc": "HuggingFace 极简框架，ToolCallingAgent 模式",
    },
    "pydanticai": {
        "label": "PydanticAI 2.x",
        "mechanism_tags": ["内部执行图", "单 Agent 工具循环"],
        "python": str(ROOT / ".venv-pyd" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "pydanticai_runner.py"),
        "desc": "类型安全新锐，输出经 Pydantic 校验",
    },
    "openai_agents": {
        "label": "OpenAI Agents SDK",
        "mechanism_tags": ["单 Agent 工具循环"],
        "python": str(ROOT / ".venv-oai" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "openai_agents_runner.py"),
        "desc": "OpenAI 官方轻量 Agent 循环 + Runner",
    },
    "googleadk": {
        "label": "Google ADK 2.x",
        "mechanism_tags": ["单 Agent 工具循环"],
        "python": str(ROOT / ".venv-adk" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "googleadk_runner.py"),
        "desc": "谷歌 Agent 开发套件，LiteLLM 桥接网关",
    },
    "maf": {
        "label": "MS Agent Framework",
        "mechanism_tags": ["单 Agent 工具循环"],
        "python": str(ROOT / ".venv-maf" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "maf_runner.py"),
        "desc": "微软 AutoGen 继任者，ChatClient.as_agent",
    },
    "llamaindex": {
        "label": "LlamaIndex Workflow",
        "mechanism_tags": ["事件驱动", "单 Agent 工具循环"],
        "python": str(ROOT / ".venv-llama" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "llamaindex_runner.py"),
        "desc": "RAG 强项框架的事件驱动 AgentWorkflow",
    },
    "metagpt": {
        "label": "MetaGPT 1.0",
        "mechanism_tags": ["单角色单动作", "中央工具循环"],
        "python": str(ROOT / ".venv-meta" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "metagpt_runner.py"),
        "desc": "SOP 驱动多角色框架，单 Role 单 Action 模式",
    },
    "jiuwen": {
        "label": "openJiuwen Core",
        "mechanism_tags": ["ReAct 式工具循环"],
        "python": str(ROOT / ".venv-jiuwen" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "jiuwen_runner.py"),
        "desc": "openEuler 社区国产生产级框架，ReActAgent 模式",
    },
    "dsh": {
        "label": "DeepSeek Harness",
        "mechanism_tags": ["插件化工具循环"],
        "python": str(ROOT / ".venv" / "Scripts" / "python.exe"),
        "script": str(RUNNERS / "dsh_runner.py"),
        "desc": "DeepSeek 官方 Node 智能体 Harness，一切皆插件（Cordis），经本地代理桥接共享中间件",
    },
}

RUN_TIMEOUT = 300

RUNNER_VARIANTS = {
    **{
        f"maf_audit_{mode}": {
            **FRAMEWORKS["maf"],
            "label": f"MAF 批量审计 · {label}",
            "mechanism_tags": [label],
            "script": str(RUNNERS / "maf_parallel_audit_runner.py"),
        }
        for mode, label in (
            ("single", "单 Agent"),
            ("serial", "固定串行图编排"),
            ("parallel", "固定并行图编排"),
        )
    },
    "maf_workflow": {
        **FRAMEWORKS["maf"],
        "label": "MS Agent Framework (parallel Workflow)",
        "mechanism_tags": ["固定并行图编排"],
        "script": str(RUNNERS / "maf_workflow_runner.py"),
    },
    "maf_magentic": {
        **FRAMEWORKS["maf"],
        "label": "MS Agent Framework (Magentic)",
        "mechanism_tags": ["动态规划执行", "多 Agent 委派"],
        "script": str(RUNNERS / "maf_magentic_runner.py"),
    },
}

def _framework_metadata(framework):
    spec = FRAMEWORKS.get(framework) or RUNNER_VARIANTS.get(framework, {})
    return {
        "framework_label": spec.get("label", framework),
        "mechanism_tags": spec.get("mechanism_tags", []),
    }


app = FastAPI(title="Agent Framework Arena")


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError):
    # FastAPI would otherwise echo invalid credential inputs in a 422 response.
    return JSONResponse(status_code=422, content={"detail": [
        {key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()
    ]})


def _owner(request):
    return model_profiles.owner_of(request.cookies.get(model_profiles.COOKIE))


def _visible(record, owner):
    record_owner = record.get("owner")
    return record_owner == owner if record_owner else os.getenv("ARENA_SHOW_LEGACY_RECORDS", "1") != "0"


class CompareRequest(BaseModel):
    task: str
    model: str
    frameworks: list[str]
    system_prompt: str = "You are a helpful assistant. 请用简体中文回答。"
    middlewares: dict = Field(default_factory=lambda: {"tracing": True})
    capabilities: dict = Field(default_factory=dict)


class WebCompareRequest(CompareRequest):
    model: str = ""
    model_config_id: str = Field(pattern=r"^[a-f0-9]{24}$")
    embedding_config_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{24}$")


class ModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=200)
    base_url: str = Field(min_length=1, max_length=2048)
    api_key: SecretStr = Field(default=SecretStr(""), max_length=4096)
    kind: Literal["chat", "embedding"] = "chat"


class KBCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class DocAdd(BaseModel):
    title: str = Field(max_length=200)
    text: str = Field(min_length=1, max_length=250_000)


class SkillInstall(BaseModel):
    markdown: str = Field(min_length=1, max_length=200_000)


class MCPRegistration(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    url: str = Field(min_length=1, max_length=2048)
    token_env: str = Field(default="", max_length=120)


class DatasetUpload(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    filename: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1, max_length=datasets.BYTES_LIMIT)


class DatasetCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tools: list[str] = Field(default_factory=list, max_length=60)
    skills: list[str] = Field(default_factory=list, max_length=60)
    knowledge: list[str] = Field(default_factory=list, max_length=60)
    native_mount: bool = False
    kb_top_k: int = Field(default=3, ge=1, le=20)


class DatasetRunRequest(BaseModel):
    model_config_id: str = Field(pattern=r"^[a-f0-9]{24}$")
    embedding_config_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{24}$")
    frameworks: list[str] = Field(min_length=1, max_length=len(FRAMEWORKS))
    system_prompt: str = Field(default="你是助手，请用简体中文回答。", max_length=30_000)
    capabilities: DatasetCapabilities = Field(default_factory=DatasetCapabilities)
    repetitions: int = Field(default=1, ge=1, le=20)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    warmup: bool = False
    comparison_track: Literal["exploratory", "framework", "integrated", "arena_loop"] = "exploratory"


_batch_tasks: dict[str, asyncio.Task] = {}


@app.get("/api/datasets")
def list_datasets(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return [datasets.public_dataset(record) for record in datasets.catalog("datasets") if _visible(record, _owner(request))]


@app.post("/api/datasets", status_code=201)
def upload_dataset(req: DatasetUpload, request: Request, response: Response):
    if not req.name.strip():
        raise HTTPException(400, "请输入评测集名称")
    try:
        owner = model_profiles.session(request, response)
        return datasets.register(req.name.strip(), req.filename, req.content, owner=owner)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, str(exc)) from exc


async def _run_dataset(batch, cases, profile, embedding_profile):
    try:
        with model_relay(profile) as gateway:
            schedule = batch.get("schedule")
            lookup = {case["id"]: case for case in cases}
            jobs = (experiments.paired_schedule(lookup, batch["frameworks"], schedule["repetitions"],
                                                schedule["seed"], int(schedule["warmup"]))
                    if schedule else ((case["id"], 0, batch["frameworks"]) for case in cases))
            for case_id, repeat, order in jobs:
                case = lookup[case_id]
                request = CompareRequest(task=case["task"], model=batch["model"],
                                         frameworks=order, **batch["config"])
                assignment = ({"id": batch["id"], "case": case_id, "repeat": repeat, "warmup": repeat < 0,
                               "track": schedule["track"], "provider_mode": "live"} if schedule else None)
                record = await run_compare(
                    request, gateway=gateway, model_source=batch["model_source"], owner=batch["owner"],
                    embedding_profile=embedding_profile, sequential=bool(schedule), experiment=assignment,
                    resource_pin=schedule and schedule["resources"], code_pin=schedule and schedule["arena"],
                    dataset_case={"dataset_id": batch["dataset_id"], "batch_id": batch["id"], "case": case},
                )
                batch["cases"].append(datasets.case_summary(record, case_id))
                datasets.write("batches", batch)
                if record.get("comparable") is False:
                    batch["status"] = "failed"
                    batch["error"] = "评测资源或运行代码发生变化，此批次已停止"
                    return
        batch["status"] = "completed"
    except asyncio.CancelledError:
        batch["status"] = "interrupted"
        raise
    except Exception:
        batch["status"] = "failed"
        batch["error"] = "批次执行失败，已完成的用例保留"
    finally:
        datasets.write("batches", batch)


@app.post("/api/datasets/{dataset_id}/runs", status_code=202)
async def start_dataset(dataset_id: str, req: DatasetRunRequest, request: Request):
    owner = _owner(request)
    try:
        dataset = datasets.read("datasets", dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "评测集不存在") from exc
    if not _visible(dataset, owner):
        raise HTTPException(404, "评测集不存在")
    if _batch_tasks:
        raise HTTPException(409, "已有批次正在执行")
    frameworks = list(dict.fromkeys(req.frameworks))
    if any(fw not in FRAMEWORKS for fw in frameworks):
        raise HTTPException(400, "评测集仅支持工作台中的通用框架执行项")
    capabilities = req.capabilities.model_dump(exclude_unset=True)
    catalog = get_capabilities()
    for field, key, id_key in (("tools", "tools", "name"), ("skills", "skills", "name"),
                               ("knowledge", "knowledge_bases", "id")):
        missing = set(capabilities.get(field, [])) - {item[id_key] for item in catalog[key]}
        if missing:
            raise HTTPException(400, f"选择的资源已不可用：{', '.join(sorted(missing))}")
    profile = _load_model(owner, req.model_config_id, "chat")
    embedding_profile = _load_model(owner, req.embedding_config_id, "embedding") if req.embedding_config_id else None
    batch = {
        "id": uuid.uuid4().hex[:12], "created_at": time.time(), "status": "running",
        "model": profile["model"], "owner": owner, "model_source": _model_source(profile),
        "frameworks": frameworks, "dataset_id": dataset_id,
        "dataset_name": dataset["name"], "total": len(dataset["cases"]), "cases": [],
        "config": {"system_prompt": req.system_prompt, "capabilities": capabilities},
    }
    if req.comparison_track != "exploratory" or req.repetitions > 1 or req.warmup:
        if req.comparison_track == "exploratory":
            raise HTTPException(400, "配对评测需要选择对照方式")
        if req.comparison_track == "framework" and any(capabilities.get(key) for key in ("tools", "skills", "knowledge")):
            if not capabilities.get("native_mount") or {"baseline", "metagpt"} & set(frameworks):
                raise HTTPException(400, "框架自主赛道需要 MCP 挂载和支持原生工具的执行项")
        if req.comparison_track == "arena_loop" and capabilities.get("native_mount"):
            raise HTTPException(400, "Arena 工具循环赛道需要选择出口注入")
        batch["schedule"] = {"repetitions": req.repetitions, "seed": req.seed, "warmup": req.warmup,
                             "track": req.comparison_track, "arena": experiments.code_revision(ROOT),
                             "resources": experiments.resource_snapshot(capabilities)}
        batch["total"] *= req.repetitions + int(req.warmup)
    if embedding_profile and capabilities.get("knowledge"):
        batch["embedding_source"] = _embedding_source(embedding_profile)
    datasets.write("batches", batch)
    task = asyncio.create_task(_run_dataset(batch, dataset["cases"], profile, embedding_profile))
    _batch_tasks[batch["id"]] = task
    task.add_done_callback(lambda _: _batch_tasks.pop(batch["id"], None))
    return datasets.public_run(batch)


def _batch_status(record):
    if record["status"] == "running" and record["id"] not in _batch_tasks:
        return dict(record, status="interrupted")
    return record


@app.get("/api/dataset-runs")
def list_dataset_runs(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return [datasets.public_run(_batch_status(record)) for record in datasets.catalog("batches")
            if _visible(record, _owner(request))][:30]


@app.get("/api/dataset-runs/{batch_id}")
def get_dataset_run(batch_id: str, request: Request, response: Response):
    try:
        record = datasets.read("batches", batch_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "评测批次不存在") from exc
    if not _visible(record, _owner(request)):
        raise HTTPException(404, "评测批次不存在")
    response.headers["Cache-Control"] = "no-store"
    return datasets.public_run(_batch_status(record), detail=True)


@app.get("/api/capabilities")
def get_capabilities():
    from capabilities import list_skills, list_kbs, refresh_registry
    servers = external_mcp.list_servers()
    tool_sources = {tool["name"]: server["name"] for server in servers for tool in server["tools"]}
    return {
        "tools": [
            {"name": n, "description": s["description"], "source": tool_sources.get(n),
             "remote_name": s.get("remote_name")}
            for n, s in refresh_registry().items() if n not in {"load_skill", "search_knowledge"}
        ],
        "mcp_servers": [external_mcp.public_server(server) for server in servers],
        "skills": [
            {"name": s["name"], "description": s["description"], "chars": s["chars"]}
            for s in list_skills()
        ],
        "knowledge_bases": list_kbs(),
        "prompt_templates": [
            {"id": "default", "label": "通用助手", "text": "You are a helpful assistant. 请用简体中文回答。"},
            {"id": "concise", "label": "简洁专家", "text": "你是资深专家。直接给结论，不解释过程，回答不超过100字。用简体中文。"},
            {"id": "teacher", "label": "教学讲解", "text": "你是耐心的老师。用类比和例子讲解，最后给一句总结。用简体中文。"},
            {"id": "strict", "label": "严格格式", "text": "你是严谨的助手。只输出 JSON 对象，键为 answer（字符串）和 confidence（0-1 数字），不要输出其他内容。"},
        ],
    }


@app.post("/api/mcp", status_code=201)
async def register_mcp(req: MCPRegistration):
    name, url, token_env = req.name.strip(), req.url.strip(), req.token_env.strip()
    if not name:
        raise HTTPException(400, "请输入 MCP 名称")
    try:
        async with httpx.AsyncClient(timeout=external_mcp.REMOTE_TIMEOUT + 3, trust_env=False) as client:
            response = await client.post(external_mcp.bridge_url("discover"),
                                         json={"url": url, "token_env": token_env})
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Arena MCP 网关不可用，请检查 8011 服务") from exc
    if response.is_error:
        try:
            body = response.json()
        except ValueError:
            body = {}
        message = body.get("detail") or "Arena MCP 网关不可用或版本过旧"
        raise HTTPException(400 if response.status_code == 400 else 502, message)
    return external_mcp.save_server(name, url, token_env, response.json()["tools"])


@app.delete("/api/mcp/{server_id}")
def remove_mcp(server_id: str):
    if not external_mcp.delete_server(server_id):
        raise HTTPException(404, "MCP 服务未注册")
    return {"ok": True}


@app.post("/api/skills", status_code=201)
def skill_install(req: SkillInstall):
    from capabilities import install_skill
    try:
        return install_skill(req.markdown)
    except (ValueError, FileExistsError) as exc:
        raise HTTPException(409 if isinstance(exc, FileExistsError) else 400, str(exc)) from exc


@app.get("/api/evaluations")
def list_evaluations():
    return [{
        "id": REIMBURSEMENT_CASE, "label": "报销评测", "task": REIMBURSEMENT_TASK,
        "system_prompt": "你是严谨的办公助理，回答用中文，简洁。",
        "capabilities": {
            "native_mount": True, "tools": ["calculator"],
            "skills": ["data-analyst"], "knowledge": ["company-facts"],
        },
    }]


@app.post("/api/kb")
def kb_create(req: KBCreate):
    from capabilities import create_kb
    if not req.name.strip():
        raise HTTPException(400, "请输入知识库名称")
    return {"id": create_kb(req.name.strip())}


@app.delete("/api/kb/{kb_id}")
def kb_delete(kb_id: str):
    from capabilities import delete_kb
    if not delete_kb(kb_id):
        raise HTTPException(404, "kb not found")
    return {"ok": True}


@app.post("/api/kb/{kb_id}/doc")
def kb_add_doc(kb_id: str, req: DocAdd):
    from capabilities import add_doc
    if not req.text.strip():
        raise HTTPException(400, "请输入文档内容")
    try:
        n = add_doc(kb_id, req.title.strip() or "未命名", req.text.strip())
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    return {"docs": n}


@app.get("/api/kb/{kb_id}/search")
def kb_search(kb_id: str, q: str, request: Request, response: Response, embedding_config_id: str | None = None):
    profile = _load_model(_owner(request), embedding_config_id, "embedding") if embedding_config_id else None
    response.headers["Cache-Control"] = "no-store"
    try:
        return knowledge_access.search(q, kb_id=kb_id, kb_ids=[kb_id], profile=profile)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


class ScopedKnowledgeSearch(BaseModel):
    query: str = Field(min_length=1, max_length=50_000)
    kb_id: str | None = Field(default=None, max_length=100)
    top_k: int = Field(default=3, ge=1, le=20)


@app.post("/internal/knowledge/search", include_in_schema=False)
def search_for_run(req: ScopedKnowledgeSearch, request: Request, response: Response):
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(404, "检索会话不存在")
    try:
        result = knowledge_access.search_leased(auth[7:], req.query, req.kb_id, req.top_k)
    except KeyError as exc:
        raise HTTPException(404, "检索会话不存在") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    response.headers["Cache-Control"] = "no-store"
    return result


MIDDLEWARE_CATALOG = [
    {"id": "tracing", "label": "Trace 跟踪", "desc": "记录每次 LLM 调用的耗时/token/消息，生成执行轨迹", "default": True},
    {"id": "prompt_prefix", "label": "提示词注入", "desc": "向所有框架的 system prompt 前注入统一指令", "default": False, "param": "text"},
    {"id": "token_budget", "label": "Token 预算", "desc": "限制每次 LLM 调用的最大输出 token 数", "default": False, "param": "number"},
    {"id": "memory", "label": "长期记忆", "desc": "跨轮次记忆：自动记录结论，下次相似任务注入历史记忆（scope 隔离）", "default": False, "param": "memory"},
    {"id": "context_window", "label": "上下文窗口", "desc": "滑动窗口裁剪：保留 system + 最近 N 条消息，丢弃部分压缩为摘要", "default": False, "param": "number"},
]


@app.get("/api/middlewares")
def list_middlewares():
    return MIDDLEWARE_CATALOG


@app.get("/api/memory")
def memory_scopes(request: Request, response: Response):
    import memory_store
    response.headers["Cache-Control"] = "no-store"
    owner = _owner(request)
    return memory_store.list_scopes(model_profiles.memory_path(owner)) if owner else {}


@app.get("/api/memory/{scope}")
def memory_items(scope: str, request: Request, response: Response):
    import memory_store
    response.headers["Cache-Control"] = "no-store"
    owner = _owner(request)
    return memory_store._load(model_profiles.memory_path(owner)).get(scope, []) if owner else []


@app.delete("/api/memory/{scope}")
def memory_clear(scope: str, request: Request):
    import memory_store
    owner = _owner(request)
    return {"ok": bool(owner and memory_store.clear_scope(scope, model_profiles.memory_path(owner)))}


async def run_one(fw: str, payload: dict, *, stagger=True) -> dict:
    specs = FRAMEWORKS | RUNNER_VARIANTS
    spec = specs[fw]
    # Gateway rate-limits bursts; stagger framework starts a little.
    if stagger:
        await asyncio.sleep(list(specs).index(fw) * 1.2)
    launched = time.perf_counter()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("ARENA_GATEWAY_KEY", None)
    env.pop("ARENA_BENCHMARK_MODEL_KEY", None)
    env.pop("ARENA_MODEL_ENCRYPTION_KEY", None)
    for name in os.environ:
        if name.upper().startswith("ARENA_MCP_TOKEN_"):
            env.pop(name, None)
    payload = dict(payload)
    if memory_path := payload.pop("_arena_memory_path", None):
        env["ARENA_MEMORY_STORE"] = memory_path
    proc = await asyncio.create_subprocess_exec(
        spec["python"], spec["script"],
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(ROOT),
        env=env,
    )
    communication = asyncio.create_task(
        proc.communicate(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    )
    try:
        out, err = await asyncio.wait_for(asyncio.shield(communication), timeout=RUN_TIMEOUT)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        with suppress(ProcessLookupError):
            proc.kill()
        with suppress(OSError):
            await communication
        if isinstance(exc, asyncio.CancelledError):
            raise
        return {"framework": fw, "error": f"timeout >{RUN_TIMEOUT}s", "status": "timeout",
                "end_to_end_s": round(time.perf_counter() - launched, 6)}
    text = out.decode("utf-8", errors="replace").strip()
    result = None
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                candidate = json.loads(line)
                if isinstance(candidate, dict) and ("answer" in candidate or "error" in candidate):
                    result = candidate
                    break
            except json.JSONDecodeError:
                continue
    if result is None:
        tail = (err.decode("utf-8", errors="replace") or text)[-800:]
        return {"framework": fw, "error": f"runner crashed: {tail}", "status": "crashed",
                "end_to_end_s": round(time.perf_counter() - launched, 6)}
    result["framework"] = fw
    result["end_to_end_s"] = round(time.perf_counter() - launched, 6)
    return result


@app.get("/api/frameworks")
def list_frameworks():
    return [
        {"id": k, "label": v["label"], "desc": v["desc"], "mechanism_tags": v["mechanism_tags"]}
        for k, v in FRAMEWORKS.items()
    ]


def _require_gateway():
    try:
        return gateway_config()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


def _load_model(owner, model_id, kind=None):
    try:
        profile = model_profiles.load(owner, model_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "当前浏览器没有这个模型配置") from exc
    except (InvalidToken, ValueError) as exc:
        raise HTTPException(503, "无法读取模型配置，请检查服务的密钥存储") from exc
    if kind and profile["kind"] != kind:
        raise HTTPException(400, "请选择对话模型" if kind == "chat" else "请选择向量模型")
    return profile


def _model_source(profile):
    return {"system": "custom", "config_id": profile["id"], "name": profile["name"],
            "endpoint_revision": experiments.digest(profile.get("base_url"))}


def _embedding_source(profile):
    return {**_model_source(profile), "model": profile["model"]}


@app.get("/api/models")
def list_models(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return model_profiles.list_models(_owner(request))


@app.post("/api/models", status_code=201)
def add_model(req: ModelCreate, request: Request, response: Response):
    owner = model_profiles.session(request, response)
    try:
        return model_profiles.create(owner, req.name, req.model, req.base_url, req.api_key.get_secret_value().strip(),
                                     req.kind)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/models/{model_id}/test")
def test_model(model_id: str, request: Request):
    profile = _load_model(_owner(request), model_id)
    try:
        if profile["kind"] == "embedding":
            from embedder import request_vectors

            with httpx.Client(timeout=20, follow_redirects=False, trust_env=False) as client:
                vector = request_vectors(client, profile, ["Arena embedding connection test"])[0]
            return {"ok": True, "dimensions": len(vector)}
        model_profiles.check(profile)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, f"模型服务返回 HTTP {exc.response.status_code}，请检查 API 地址、密钥和模型 ID") from exc
    except (httpx.HTTPError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise HTTPException(502, "无法连接模型服务或读取有效响应") from exc
    except ValueError as exc:
        message = str(exc) if str(exc).startswith("模型 API") else "模型服务的响应格式无效"
        raise HTTPException(502, message) from exc
    return {"ok": True}


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str, request: Request):
    try:
        model_profiles.delete(_owner(request), model_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "当前浏览器没有这个模型配置") from exc
    return {"ok": True}


@app.post("/api/compare")
async def compare(req: WebCompareRequest, request: Request, response: Response):
    owner = _owner(request)
    profile = _load_model(owner, req.model_config_id, "chat")
    embedding_profile = _load_model(owner, req.embedding_config_id, "embedding") if req.embedding_config_id else None
    response.headers["Cache-Control"] = "no-store"
    with model_relay(profile) as gateway:
        return await run_compare(req.model_copy(update={"model": profile["model"]}), gateway=gateway,
                                 model_source=_model_source(profile), owner=owner,
                                 embedding_profile=embedding_profile)


async def run_compare(req: CompareRequest, *, gateway=None, model_source=None, sequential=False,
                      dataset_case=None, owner=None, embedding_profile=None, experiment=None,
                      resource_pin=None, code_pin=None):
    if not req.task.strip():
        raise HTTPException(400, "task is empty")
    unknown = [f for f in req.frameworks if f not in FRAMEWORKS and f not in RUNNER_VARIANTS]
    if unknown:
        raise HTTPException(400, f"unknown frameworks: {unknown}")
    if not req.frameworks:
        raise HTTPException(400, "select at least one framework")
    base_url, api_key = gateway if gateway is not None else _require_gateway()
    middlewares = {"tracing": True, **req.middlewares}
    middlewares.pop("benchmark_generation", None)
    capabilities = {name: value for name, value in (req.capabilities or {}).items() if name != "knowledge_ticket"}
    payload = {
        "task": req.task,
        "model": req.model,
        "base_url": base_url,
        "api_key": api_key,
        "system_prompt": req.system_prompt,
        "middlewares": middlewares,
        "capabilities": capabilities,
    }
    if owner and middlewares.get("memory"):
        payload["_arena_memory_path"] = str(model_profiles.memory_path(owner))
    if experiment:
        if not sequential:
            raise ValueError("paired blocks must run sequentially")
        if middlewares.get("memory") or not middlewares.get("tracing"):
            raise ValueError("paired blocks need tracing and isolated memory")
        payload["comparison_track"] = experiment["track"]
        middlewares["benchmark_generation"] = {"temperature": 0, "top_p": 1}
    resources = experiments.resource_snapshot(capabilities)
    revision = experiments.code_revision(ROOT)
    stable = (resource_pin is None or resource_pin == resources) and (code_pin is None or code_pin == revision)
    started = time.perf_counter()

    async def run_with_name(fw):
        p = dict(payload, framework=fw)
        try:
            if experiment and not stable:
                result = {"framework": fw, "error": "实验配置已发生变化", "status": "configuration_changed"}
            elif experiment:
                with tempfile.TemporaryDirectory(prefix="arena-eval-") as directory:
                    p["_arena_memory_path"] = str(Path(directory) / "memory.json")
                    result = await run_one(fw, p, stagger=False)
            else:
                result = await run_one(fw, p, stagger=not sequential)
        except Exception as exc:
            result = {"framework": fw, "error": f"runner failed: {type(exc).__name__}: {exc}"}
        if result.get("error"):
            result["error"] = str(result["error"]).replace(api_key, "[redacted]")
            if ticket:
                result["error"] = result["error"].replace(ticket, "[redacted]")
        execution = result.get("execution") or {"track": "unverified", "resource_mode": "unverified",
                                                "status": "failed" if result.get("error") else "unverified"}
        mode = execution["resource_mode"]
        result["execution"] = execution
        result["ok"] = run_ok(result)
        result.setdefault("status", "completed" if result["ok"] else "failed")
        result["resource_mode"] = mode
        result.update(_framework_metadata(fw))
        result["evaluation"] = (
            datasets.grade(dataset_case["dataset_id"], dataset_case["case"], result, mode)
            if dataset_case else evaluate(req.task, result, mode)
        )
        return result

    frameworks = dict.fromkeys(req.frameworks)
    with knowledge_access.lease(capabilities.get("knowledge") if owner or embedding_profile else None,
                                embedding_profile) as ticket:
        if ticket:
            payload["capabilities"] = {**capabilities, "knowledge_ticket": ticket}
        if sequential:
            results = [await run_with_name(fw) for fw in frameworks]
        else:
            results = await asyncio.gather(*(run_with_name(fw) for fw in frameworks))
    record = {
        "id": uuid.uuid4().hex[:12],
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": req.task,
        "model": req.model,
        "system_prompt": req.system_prompt,
        "middlewares": middlewares,
        "capabilities": capabilities,
        "measurement": MEASUREMENT,
        "wall_s": round(time.perf_counter() - started, 2),
        "manifest": experiments.make_manifest(req, resources, revision, model_source,
                                              _embedding_source(embedding_profile) if embedding_profile else None,
                                              dataset_case, experiment),
        "results": results,
    }
    record["manifest"]["middlewares"] = middlewares
    if experiment:
        record["experiment"] = experiment
        record["comparable"] = (stable and resources == experiments.resource_snapshot(capabilities)
                                and revision == experiments.code_revision(ROOT))
    if model_source is not None:
        record["model_source"] = model_source
    if embedding_profile and capabilities.get("knowledge"):
        record["embedding_source"] = _embedding_source(embedding_profile)
    if owner:
        record["owner"] = owner
    if dataset_case:
        record["dataset"] = {key: dataset_case[key] for key in ("dataset_id", "batch_id")}
        record["dataset"]["case_id"] = dataset_case["case"]["id"]
    record["config_id"] = _config_id(record)
    for result in results:
        _attach_trace_metrics(record, result)
    path = RESULTS / f"{record['id']}.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)
    return {key: value for key, value in record.items() if key != "owner"}


@app.get("/api/history")
def history(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    items = []
    for r in _visible_runs(_owner(request), newest_first=True):
        try:
            items.append({
                "id": r["id"], "ts": r["ts"], "task": r["task"][:80],
                "model": r["model"],
                "frameworks": [x["framework"] for x in r["results"]],
            })
        except Exception:  # noqa: BLE001
            continue
        if len(items) == 50:
            break
    return items


def _read_run(rid, owner):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", rid):
        raise HTTPException(404, "not found")
    try:
        record = json.loads((RESULTS / f"{rid}.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(404, "not found") from exc
    if not _visible(record, owner):
        raise HTTPException(404, "not found")
    record.pop("owner", None)
    return record


def _visible_runs(owner, newest_first=False):
    for path in sorted(RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=newest_first):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if _visible(record, owner):
            yield record


@app.get("/api/history/{rid}")
def history_detail(rid: str, request: Request, response: Response):
    record = _read_run(rid, _owner(request))
    response.headers["Cache-Control"] = "no-store"
    for result in record["results"]:
        sample = _attach_trace_metrics(record, result)
        result.update({key: sample[key] for key in (
            "ok", "resource_mode", "evaluation", "framework_label", "mechanism_tags",
        )})
    return record


def _avg(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 2) if vals else None


def _config_id(record):
    config = {key: record.get(key) for key in ("capabilities", "system_prompt", "middlewares")}
    if manifest := record.get("manifest"):
        config.update({"resource_revision": manifest["resources"]["revision"], "arena": manifest["arena"],
                       "grading": manifest["grading"], "provider_mode": manifest["provider_mode"],
                       "comparison_track": manifest["comparison_track"]})
    source = record.get("model_source") or {}
    if source.get("system") == "custom":
        config["model_config_id"] = source["config_id"]
    if embedding := record.get("embedding_source"):
        config["embedding_config_id"] = embedding["config_id"]
    data = json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()[:12]
    return digest if config["system_prompt"] is not None else f"legacy-{digest}"


def _resource_mode(record, result):
    if result.get("resource_mode"):
        return result["resource_mode"]
    cap = record.get("capabilities") or {}
    if not any(cap.get(key) for key in ("tools", "skills", "knowledge")):
        return "none"
    if cap.get("native_mount") and result.get("framework") not in {"baseline", "metagpt"}:
        return "native"
    return "egress"


def _legacy_task_echo(step, task):
    result = step.get("result")
    return bool(task and step.get("kind") == "tool" and step.get("native") and not step.get("timing_source")
                and step.get("elapsed_s") == 0 and isinstance(result, str) and result.strip() == task)


def _display_trace(record, result):
    if (record.get("middlewares") or {}).get("tracing") is False:
        return []
    task = str(record.get("task") or "").strip()
    return [{**step, "result": None, "legacy_task_echo": True}
            if _legacy_task_echo(step, task) else step for step in result.get("trace") or []]


def _trace_summary(record, result):
    saved = result.get("trace_summary") or {}
    measurement = saved.get("measurement") or record.get("measurement") or "legacy"
    if (record.get("middlewares") or {}).get("tracing") is False:
        return {**summarize_trace([], enabled=False), "measurement": measurement}
    trace = result.get("trace") or []
    if measurement == MEASUREMENT:
        return summarize_trace(trace)
    summary = {**saved, "measurement": measurement, "trace_state": "recorded" if trace else "missing"}
    if trace:
        models = [step for step in trace if is_model_step(step)]
        summary["tool_requests"] = sum(len(step.get("tool_calls") or []) for step in models) if models else None
        summary["legacy_tool_records"] = sum(step.get("kind") == "tool" for step in trace)
        task = str(record.get("task") or "").strip()
        summary["legacy_suspect_results"] = sum(_legacy_task_echo(step, task) for step in trace)
    return summary


def _attach_trace_metrics(record, result):
    summary = _trace_summary(record, result)
    sample = _sample(record, result, summary)
    result["trace"] = _display_trace(record, result)
    result.update(tokens=sample["tokens"], trace_summary=summary, overhead_s=sample["overhead_s"],
                  llm_active_s=sample["llm_active_s"])
    return sample


def _sample(record, result, summary=None):
    if summary is None:
        summary = _trace_summary(record, result)
    measurement = summary.get("measurement") or record.get("measurement") or "legacy"
    mode = _resource_mode(record, result)
    elapsed = result.get("elapsed_s")
    llm_s = summary.get("llm_time_s")
    active_s = summary.get("llm_active_s")
    if active_s is None and summary.get("gateway_attempts") == 1:
        active_s = llm_s
    ok = run_ok(result)
    metadata = _framework_metadata(result.get("framework"))
    execution = result.get("execution") or {}
    return {
        "framework_label": result.get("framework_label") or metadata["framework_label"],
        "mechanism_tags": result.get("mechanism_tags", metadata["mechanism_tags"]),
        "run_id": record["id"], "ts": record["ts"], "task": record["task"],
        "model": record["model"], "framework": result.get("framework"),
        "ok": ok,
        "error": (str(result.get("error"))[:120] if result.get("error")
                  else None if ok else "空回答"),
        "elapsed_s": elapsed,
        "tokens": summary.get("total_tokens") if measurement != "legacy" or summary["trace_state"] == "disabled"
                  else result.get("tokens") if result.get("tokens") is not None
                  else summary.get("total_tokens"),
        "llm_calls": summary.get("llm_calls"),
        "gateway_attempts": summary.get("gateway_attempts"),
        "tool_calls": summary.get("tool_calls"),
        "tool_requests": summary.get("tool_requests"),
        "tool_observations": summary.get("tool_observations"),
        "trace_state": summary["trace_state"],
        "tools_used": summary.get("tools_used") or [],
        "llm_time_s": llm_s,
        "llm_active_s": active_s,
        "overhead_s": (round(max(0.0, elapsed - active_s), 6)
                       if isinstance(elapsed, (int, float)) and isinstance(active_s, (int, float)) and active_s <= elapsed + 0.01 else None),
        "has_trace": summary["trace_state"] == "recorded",
        "middlewares": record.get("middlewares") or {},
        "config_id": record.get("config_id") or _config_id(record),
        "resource_mode": mode,
        "measurement": measurement,
        "provider_mode": (record.get("manifest") or {}).get("provider_mode", "legacy"),
        "evaluation": result.get("evaluation"),
        "execution": result.get("execution"),
        "end_to_end_s": result.get("end_to_end_s"),
        "status": result.get("status"),
        "experiment": record.get("experiment"),
        "cohort": experiments.digest([record.get("model"), record.get("task"), record.get("config_id") or _config_id(record),
                                      measurement, mode, execution.get("track"), execution.get("retrieval_modes"),
                                      execution.get("generation_profiles"),
                                      (result.get("evaluation") or {}).get("version"),
                                      (record.get("experiment") or {}).get("id")])[:12],
    }


def _matches_sample(sample, resource_mode, measurement, case):
    return ((not resource_mode or sample["resource_mode"] == resource_mode)
            and (not measurement or sample["measurement"] == measurement)
            and (not case or (sample["evaluation"] or {}).get("case") == case))


def _benchmark_batch(record):
    return (record.get("experiment") or {}).get("id") or (record.get("dataset") or {}).get("batch_id")


@app.get("/api/aggregate")
def aggregate(request: Request, response: Response, model: str = "", task: str = "", task_exact: str = "",
              resource_mode: str = "", measurement: str = "", config_id: str = "", case: str = "", cohort: str = "",
              batch: str = ""):
    """Cross-run per-framework statistics for the unified dashboard.

    Filters: model (exact id), task (substring), task_exact (full task text).
    """
    response.headers["Cache-Control"] = "no-store"
    all_runs = list(_visible_runs(_owner(request)))

    # distinct tasks for the dashboard task picker (respect model filter)
    task_counts = {}
    batches = {}
    for r in all_runs:
        if batch_id := _benchmark_batch(r):
            recent = batches.setdefault(batch_id, {
                "id": batch_id, "runs": 0, "latest": r["ts"], "model": r["model"],
                "provider_mode": (r.get("manifest") or {}).get("provider_mode", "legacy"),
            })
            recent["runs"] += 1
            recent["latest"] = max(recent["latest"], r["ts"])
        if batch and _benchmark_batch(r) != batch:
            continue
        if model and r.get("model") != model:
            continue
        t = r.get("task") or ""
        task_counts[t] = task_counts.get(t, 0) + 1
    tasks = [{"task": t, "runs": n} for t, n in
             sorted(task_counts.items(), key=lambda kv: -kv[1])]

    runs = []
    configs = {}
    for r in all_runs:
        if batch and _benchmark_batch(r) != batch:
            continue
        if model and r.get("model") != model:
            continue
        if task_exact and (r.get("task") or "") != task_exact:
            continue
        if task and task.lower() not in (r.get("task") or "").lower():
            continue
        config = r.get("config_id") or _config_id(r)
        cap = r.get("capabilities") or {}
        mw = r.get("middlewares") or {}
        row = configs.setdefault(config, {
            "id": config, "runs": 0, "native_requested": bool(cap.get("native_mount")),
            "resources": [name for key in ("tools", "skills", "knowledge") for name in cap.get(key) or []],
            "middlewares": sorted(key for key, value in mw.items() if value),
            "prompt_known": r.get("system_prompt") is not None,
        })
        row["runs"] += 1
        if not config_id or config_id == config:
            runs.append(r)

    per_fw = {}
    cohorts = {}
    matched_runs = set()
    for r in runs:
        for x in r.get("results", []):
            fw = x.get("framework")
            if not fw:
                continue
            sample = _sample(r, x)
            if _matches_sample(sample, resource_mode, measurement, case) and not (sample.get("experiment") or {}).get("warmup"):
                key = sample["cohort"]
                group = cohorts.setdefault(key, {"id": key, "samples": 0, "model": sample["model"], "task": sample["task"],
                    "mode": sample["resource_mode"], "track": (sample.get("execution") or {}).get("track"),
                    "grading": (sample.get("evaluation") or {}).get("version"),
                    "provider_mode": sample["provider_mode"]})
                group["samples"] += 1
                if cohort and key != cohort:
                    continue
                per_fw.setdefault(fw, []).append(sample)
                matched_runs.add(r["id"])

    frameworks = []
    all_samples = [sample for samples in per_fw.values() for sample in samples]
    measurement_versions = {sample["measurement"] for sample in all_samples}
    mixed_measurement = len(measurement_versions) > 1
    mixed_cohorts = len({sample["cohort"] for sample in all_samples}) > 1
    mixed_sdks = any(len({(sample.get("execution") or {}).get("sdk_version") for sample in rows}) > 1
                     for rows in per_fw.values())
    overview = mixed_cohorts or mixed_sdks
    metric_measurement = next((version for version in (MEASUREMENT, "gateway-v2", "legacy")
                               if version in measurement_versions), None)
    if metric_measurement is None and len(measurement_versions) == 1:
        metric_measurement = next(iter(measurement_versions))
    performance_samples = [
        sample for sample in all_samples if sample["ok"] and sample["measurement"] == metric_measurement
    ]
    skip_fixture = (any(sample["provider_mode"] == "deterministic_fixture" for sample in performance_samples)
                    and any(sample["provider_mode"] != "deterministic_fixture" for sample in performance_samples))
    averages = {
        "avg_elapsed_s": "elapsed_s", "avg_tokens": "tokens", "avg_llm_calls": "llm_calls",
        "avg_gateway_attempts": "gateway_attempts", "avg_tool_calls": "tool_calls",
        "avg_llm_time_s": "llm_time_s", "avg_overhead_s": "overhead_s",
    }
    for fw, sm in per_fw.items():
        ok = [x for x in sm if x["ok"]]
        passing = [x for x in sm if (x.get("evaluation") or {}).get("passed") is True]
        measured = [x for x in ok if x["measurement"] == metric_measurement
                    and (not skip_fixture or x["provider_mode"] != "deterministic_fixture")
                    and (overview or not x["evaluation"] or x["evaluation"].get("passed") is True)]
        breakdown = [sample for sample in measured if sample["overhead_s"] is not None]
        timings = [sample["end_to_end_s"] for sample in measured if sample["end_to_end_s"] is not None]
        values = {metric: [x[field] for x in measured if isinstance(x[field], (int, float))]
                  for metric, field in averages.items()}
        evaluations = [x["evaluation"] for x in sm if x["evaluation"]]
        answers = [e["answer_correct"] for e in evaluations if e["answer_correct"] is not None]
        resources = [e["resources_verified"] for e in evaluations if e["resources_verified"] is not None]
        metadata = _framework_metadata(fw)
        frameworks.append({
            "id": fw,
            "label": metadata["framework_label"],
            "mechanism_tags": metadata["mechanism_tags"],
            "runs": len(sm),
            "success": len(ok),
            "success_rate": round(len(ok) / len(sm), 3) if sm else None,
            "timeouts": sum(x["status"] == "timeout" for x in sm),
            "passed": len(passing),
            "timing_samples": len(timings),
            "p50_end_to_end_s": experiments.percentile(timings, .5),
            "p90_end_to_end_s": experiments.percentile(timings, .9),
            "evaluated_answers": len(answers),
            "answer_accuracy": round(sum(answers) / len(answers), 3) if answers else None,
            "evaluated_resources": len(resources),
            "resource_pass_rate": round(sum(resources) / len(resources), 3) if resources else None,
            **{metric: _avg(numbers) for metric, numbers in values.items()},
            "metric_samples": {metric: len(numbers) for metric, numbers in values.items()},
            "min_elapsed_s": min(values["avg_elapsed_s"], default=None),
            "avg_llm_active_s": _avg([x["llm_active_s"] for x in breakdown]),
            "breakdown_samples": len(breakdown),
            "samples": sm,
        })
    frameworks.sort(key=lambda f: (f["p50_end_to_end_s"] is None, f["p50_end_to_end_s"] or 0, f["id"]))
    return {
        "total_runs": len(matched_runs),
        "models": sorted({r["model"] for r in all_runs}),
        "tasks": tasks,
        "batches": sorted(batches.values(), key=lambda row: (row["latest"], row["id"]), reverse=True),
        "configs": sorted(configs.values(), key=lambda item: -item["runs"]),
        "mixed_measurement": mixed_measurement,
        "mixed_cohorts": mixed_cohorts, "cohorts": list(cohorts.values()),
        "metric_scope": "overview" if overview else "cohort",
        "metric_measurement": metric_measurement,
        "metric_excludes_fixture": skip_fixture,
        "frameworks": frameworks,
    }


@app.get("/api/trace/{run_id}/{fw}")
def trace_detail(run_id: str, fw: str, request: Request, response: Response):
    """Full trace + answer of one framework in one historical run."""
    r = _read_run(run_id, _owner(request))
    response.headers["Cache-Control"] = "no-store"
    x = next((y for y in r.get("results", []) if y.get("framework") == fw), None)
    if x is None:
        raise HTTPException(404, "framework not in this run")
    summary = _trace_summary(r, x)
    sample = _sample(r, x, summary)
    return {
        "run_id": run_id, "ts": r.get("ts"), "task": r.get("task"),
        "model": r.get("model"), "framework": fw,
        "framework_label": sample["framework_label"], "mechanism_tags": sample["mechanism_tags"],
        "system_prompt": r.get("system_prompt"), "config_id": sample["config_id"],
        "resource_mode": sample["resource_mode"], "measurement": sample["measurement"],
        "evaluation": sample["evaluation"],
        "execution": sample["execution"], "manifest": r.get("manifest"), "experiment": r.get("experiment"),
        "end_to_end_s": sample["end_to_end_s"], "status": x.get("status"),
        "middlewares": r.get("middlewares"), "capabilities": r.get("capabilities"),
        "answer": x.get("answer"), "elapsed_s": x.get("elapsed_s"),
        "tokens": sample["tokens"], "error": sample["error"],
        "llm_active_s": sample["llm_active_s"], "overhead_s": sample["overhead_s"],
        "trace": _display_trace(r, x),
        "trace_summary": summary,
        "steps": x["steps"] if isinstance(x.get("steps"), list) else [],
    }


@app.get("/api/traces")
def traces_flat(request: Request, response: Response, model: str = "", task: str = "", task_exact: str = "",
                fw: str = "", limit: int = 300, resource_mode: str = "",
                measurement: str = "", config_id: str = "", case: str = "", cohort: str = "", batch: str = ""):
    """Flat cross-run trace sample list for the dashboard trace explorer."""
    response.headers["Cache-Control"] = "no-store"
    items = []
    for r in _visible_runs(_owner(request)):
        if batch and _benchmark_batch(r) != batch:
            continue
        if model and r.get("model") != model:
            continue
        if task_exact and (r.get("task") or "") != task_exact:
            continue
        if task and task.lower() not in (r.get("task") or "").lower():
            continue
        if config_id and config_id != (r.get("config_id") or _config_id(r)):
            continue
        for x in r.get("results", []):
            if fw and x.get("framework") != fw:
                continue
            sample = _sample(r, x)
            if _matches_sample(sample, resource_mode, measurement, case) and (not cohort or cohort == sample["cohort"]):
                items.append(sample)
    items.sort(key=lambda i: i["ts"], reverse=True)
    return items[:limit]


app.mount("/static", StaticFiles(directory=str(ROOT / "platform" / "static")), name="static")


@app.get("/")
def index():
    return FileResponse(str(ROOT / "platform" / "static" / "index.html"))


@app.get("/dashboard")
def dashboard():
    return FileResponse(str(ROOT / "platform" / "static" / "dashboard.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8010)
