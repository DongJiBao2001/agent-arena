# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Arena MCP resource server — the single shared resource protocol.

Exposes the platform's central capability registry (tools / skills /
knowledge) as standard MCP tools over Streamable HTTP, so every framework
can mount them through its OWN native MCP client:

    resources shared (one implementation)  ->  consumption native (each
    framework's tool loop / planning / validation / sandbox stays in charge)

Run:  .venv-crew/Scripts/python.exe platform/mcp_server.py [--port 8011]
Endpoint: http://127.0.0.1:8011/mcp

ZERO-PER-RESOURCE ADAPTATION:
- list_tools / call_tool read capabilities.TOOL_REGISTRY LIVE on every
  request and pass the registry's JSON schema straight through as MCP
  inputSchema (they are the same format). Adding a tool to the registry
  exposes it to ALL frameworks instantly — no adapter code, no restart.
- skills are discovered live from platform/skills/*/SKILL.md; dropping a
  new skill directory makes it appear in the catalog and load_skill.
- knowledge bases are read live from platform/knowledge/*.json.

PER-TASK SCOPING (query string, no per-framework adapter needed):
    /mcp?tools=calculator,search_knowledge&skills=data-analyst&kb=company-facts
The selection travels in the URL, so EVERY framework's native MCP client
honours it without any framework-specific filtering code. A URL without
any selection fields exposes the discovery catalog. In a scoped URL an
empty or omitted category grants no access to that category.
"""
import argparse
import json
import sys
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import capabilities as caps  # noqa: E402
import external_mcp as external  # noqa: E402
from trace_timing import record_mcp  # noqa: E402
from anyio import to_thread  # noqa: E402
import mcp.types as types  # noqa: E402
from mcp.server import Server  # noqa: E402
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager  # noqa: E402

server = Server("arena-resources")

# Per-request resource selection (tools / skills / kb), set from the URL
# query string in handle_mcp and read by the protocol handlers.
_current_scope: ContextVar[dict] = ContextVar("arena_scope", default={})


def _scope() -> dict:
    """Per-request selection, read from the ASGI scope's query string.

    The low-level Server handlers run inside the request's task, so the
    scope pushed by handle_mcp() is visible here via contextvar.
    """
    return _current_scope.get({})


def _allowed_tools(scope: dict) -> dict:
    """Registry names visible to this request.

    tools=... is the explicit allow-list; load_skill / search_knowledge
    are added implicitly when skills= / kb= are selected, because those
    are the access paths for the selected resources.
    """
    registry = caps.refresh_registry()
    if not scope:
        return {name: spec for name, spec in registry.items() if name in caps.TOOL_REGISTRY}
    allow = set(scope["tools"]) - {"load_skill", "search_knowledge"}
    if scope["skills"]:
        allow.add("load_skill")
    if scope["kb"]:
        allow.add("search_knowledge")
    return {name: spec for name, spec in registry.items() if name in allow}


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    """Live view of the central registry — schema passed through as-is."""
    scope = _scope()
    return [
        types.Tool(
            name=name,
            description=spec["description"],
            inputSchema=spec["parameters"],
        )
        for name, spec in _allowed_tools(scope).items()
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    started = time.perf_counter()
    result = "error: tool execution was interrupted"
    receipt = {"sources": [], "skip_reason": "not_dispatched"}
    try:
        contents = await _call_scoped_tool(name, arguments, receipt)
        result = "\n".join(item.text for item in contents)
        return contents
    finally:
        record_mcp(_scope().get("trace_capture"), name, arguments or {},
                   result, started, time.perf_counter(), **receipt)


async def _call_scoped_tool(name, arguments, receipt):
    def reject(reason, message):
        receipt["skip_reason"] = reason
        return [types.TextContent(type="text", text=message)]

    scope = _scope()
    allowed = _allowed_tools(scope)
    if name not in allowed:
        return reject("not_exposed", f"error: tool '{name}' is not enabled for this task. "
                      f"enabled: {', '.join(allowed)}")
    arguments = dict(arguments or {})
    if name == "search_knowledge":
        # The tool request cannot supply its own access scope.
        arguments.pop("knowledge_ticket", None)
        arguments.pop("kb_ids", None)
        arguments["evidence"] = receipt["sources"]
    # Pin resource access to the task's selection so the model cannot
    # wander into unselected skills / knowledge bases.
    if name == "load_skill" and scope.get("skills"):
        if arguments.get("name") not in scope["skills"]:
            return reject("outside_scope", f"error: skill '{arguments.get('name')}' not selected. "
                          f"available: {', '.join(scope['skills'])}")
    if name == "search_knowledge" and scope.get("kb"):
        if arguments.get("kb") and arguments["kb"] not in scope["kb"]:
            return reject("outside_scope", f"error: kb '{arguments['kb']}' not selected. "
                          f"available: {', '.join(scope['kb'])}")
        arguments["kb_ids"] = scope["kb"]
        if scope.get("knowledge_ticket"):
            arguments["knowledge_ticket"] = scope["knowledge_ticket"]
    remote = external.tool_spec(name)
    if not remote and external.TOOL_ID.fullmatch(name):
        return reject("not_exposed", "error: external MCP tool was removed")
    receipt["skip_reason"] = None
    result = (await external.call_remote(*remote, arguments) if remote else
              await to_thread.run_sync(caps.execute_tool, name, arguments))
    return [types.TextContent(type="text", text=str(result))]


@server.list_resources()
async def list_resources() -> list[types.Resource]:
    return [
        types.Resource(uri="skills://catalog", name="技能目录",
                       description="name + description，全文用 load_skill",
                       mimeType="text/plain"),
        types.Resource(uri="kb://catalog", name="知识库目录",
                       description="id + 名称 + 文档数",
                       mimeType="application/json"),
    ]


@server.read_resource()
async def read_resource(uri: str) -> str:
    scope = _scope()
    if str(uri) == "skills://catalog":
        if scope and not scope["skills"]:
            return "(no skills selected)"
        return caps.skills_prompt(scope.get("skills") or []) or "(no skills registered)"
    if str(uri) == "kb://catalog":
        kbs = caps.list_kbs()
        if scope:
            kbs = [k for k in kbs if k["id"] in scope["kb"]]
        return json.dumps(kbs, ensure_ascii=False, indent=2)
    return f"unknown resource: {uri}"


def build_app(port: int):
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Mount, Route

    manager = StreamableHTTPSessionManager(
        app=server, json_response=True, stateless=True,
    )

    async def handle_mcp(scope, receive, send):
        qs = parse_qs(scope.get("query_string", b"").decode("utf-8"), keep_blank_values=True)

        def _csv(key):
            vals = []
            for raw in qs.get(key, []):
                vals += [v.strip() for v in raw.split(",") if v.strip()]
            return vals

        fields = ("tools", "skills", "kb")
        selection = {key: _csv(key) for key in fields} if any(key in qs for key in fields) else {}
        if selection and qs.get("knowledge_ticket"):
            selection["knowledge_ticket"] = qs["knowledge_ticket"][0]
        if selection and qs.get("trace_capture"):
            selection["trace_capture"] = qs["trace_capture"][0]
        token = _current_scope.set(selection)
        try:
            await manager.handle_request(scope, receive, send)
        finally:
            _current_scope.reset(token)

    async def scan_external(request):
        try:
            data = await request.json()
            url, token_env = data["url"], data.get("token_env", "")
            if not isinstance(url, str) or not isinstance(token_env, str):
                raise ValueError("MCP 连接参数格式无效")
            return JSONResponse({"tools": await external.discover(url, token_env)})
        except (ValueError, KeyError, TypeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        except Exception:
            return JSONResponse({"detail": "无法连接外部 MCP 或读取工具目录，请检查地址、认证和服务状态"},
                                status_code=502)

    async def call_external(request):
        data = await request.json()
        tool = external.tool_spec(data["tool"])
        if not tool:
            return JSONResponse({"result": "error: external MCP tool was removed"}, status_code=404)
        return JSONResponse({"result": await external.call_remote(*tool, data["arguments"])})

    @asynccontextmanager
    async def lifespan(app):
        async with manager.run():
            print(f"[arena-mcp] live registry on http://127.0.0.1:{port}/mcp "
                  f"({len(caps.TOOL_REGISTRY)} tools, "
                  f"{len(caps.list_skills())} skills, "
                  f"{len(caps.list_kbs())} kbs)", flush=True)
            yield

    app = Starlette(
        routes=[
            Route("/mcp/discover", scan_external, methods=["POST"]),
            Route("/mcp/call", call_external, methods=["POST"]),
            Mount("/mcp", app=handle_mcp),
        ],
        lifespan=lifespan,
    )
    return app


def main():
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    args = ap.parse_args()
    uvicorn.run(build_app(args.port), host="127.0.0.1", port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
