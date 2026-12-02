# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Registered remote MCP tools. The MCP service owns upstream connections."""
import ipaddress
import json
import os
import re
import socket
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import anyio
import httpx

from resource_files import RESOURCE_DIR, write_json

SERVERS_DIR = RESOURCE_DIR / "mcp"
MCP_URL = "http://127.0.0.1:8011/mcp"
TOOL_ID = re.compile(r"ext_([a-f0-9]{12})_([a-zA-Z0-9_-]{1,47})")
NAME = re.compile(r"[a-zA-Z0-9_-]{1,47}")
SECRET_VAR = re.compile(r"ARENA_MCP_TOKEN_[A-Z0-9_]+")
REMOTE_TIMEOUT = 18


def bridge_url(name):
    url = os.environ.get("ARENA_MCP_URL", MCP_URL)
    return url.rstrip("/") + "/" + name


def list_servers():
    servers = []
    for path in sorted(SERVERS_DIR.glob("*.json")):
        try:
            servers.append(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            continue
    return servers


def public_server(server):
    return {key: server[key] for key in ("id", "name", "url", "tools")} | {
        "authenticated": bool(server.get("token_env")),
    }


def save_server(name, url, token_env, tools):
    server_id = uuid.uuid4().hex[:12]
    server = {
        "id": server_id, "name": name, "url": url, "token_env": token_env,
        "tools": [dict(tool, name=f"ext_{server_id}_{tool['alias']}") for tool in tools],
    }
    write_json(SERVERS_DIR / f"{server_id}.json", server)
    return public_server(server)


def tool_spec(name):
    match = TOOL_ID.fullmatch(name)
    if not match:
        return None
    path = SERVERS_DIR / f"{match[1]}.json"
    if not path.is_file():
        return None
    try:
        server = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return next(((server, tool) for tool in server["tools"] if tool["name"] == name), None)


def delete_server(server_id):
    if not re.fullmatch(r"[a-f0-9]{12}", server_id):
        return False
    try:
        (SERVERS_DIR / f"{server_id}.json").unlink()
    except FileNotFoundError:
        return False
    return True


def validate_target(url, token_env):
    try:
        target = urlsplit(url)
        port = target.port
    except ValueError as exc:
        raise ValueError("MCP 地址格式无效") from exc
    host = target.hostname
    if (target.scheme not in {"http", "https"} or not host or target.username is not None
            or target.query or target.fragment):
        raise ValueError("使用完整的 HTTP(S) MCP 地址，认证请配置独立环境变量")
    trusted = {name.strip().lower() for name in os.getenv("ARENA_MCP_TRUSTED_HOSTS", "").split(",")}
    if host not in trusted:
        if target.scheme != "https":
            raise ValueError("公网 MCP 使用 HTTPS，内网或本地地址需配置 ARENA_MCP_TRUSTED_HOSTS")
        addresses = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
        if any(not ipaddress.ip_address(address[4][0]).is_global for address in addresses):
            raise ValueError("该主机需要加入 ARENA_MCP_TRUSTED_HOSTS")
    if token_env and not SECRET_VAR.fullmatch(token_env):
        raise ValueError("认证环境变量使用 ARENA_MCP_TOKEN_ 前缀")


def _http_client(headers=None, timeout=None, auth=None):
    return httpx.AsyncClient(headers=headers, timeout=timeout, auth=auth, trust_env=False)


@asynccontextmanager
async def _session(url, token_env):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    with anyio.fail_after(REMOTE_TIMEOUT):
        await anyio.to_thread.run_sync(validate_target, url, token_env, abandon_on_cancel=True)
        token = os.getenv(token_env) if token_env else None
        if token_env and not token:
            raise ValueError("MCP 服务进程缺少配置的认证环境变量")
        headers = {"Authorization": f"Bearer {token}"} if token else None
        async with streamablehttp_client(
            url, headers=headers, httpx_client_factory=_http_client,
            timeout=REMOTE_TIMEOUT, sse_read_timeout=REMOTE_TIMEOUT,
        ) as (receive, send, _):
            async with ClientSession(receive, send) as session:
                await session.initialize()
                yield session


async def discover(url, token_env):
    tools = []
    async with _session(url, token_env) as session:
        cursor = None
        for _ in range(10):
            page = await session.list_tools(cursor=cursor)
            for tool in page.tools:
                if tool.inputSchema.get("type") != "object":
                    continue
                # The gateway's aliases must fit the most restrictive runner names.
                alias = re.sub(r"[^a-zA-Z0-9_-]", "_", tool.name)[:47]
                if alias != tool.name:
                    import hashlib
                    suffix = hashlib.sha256(tool.name.encode()).hexdigest()[:8]
                    alias = f"{alias[:38]}_{suffix}"
                if not NAME.fullmatch(alias) or any(item["alias"] == alias for item in tools):
                    continue
                tools.append({"remote_name": tool.name, "alias": alias,
                              "description": (tool.description or tool.name)[:2000],
                              "parameters": tool.inputSchema})
            cursor = page.nextCursor
            if not cursor:
                break
        else:
            raise ValueError("MCP 工具目录超过分页上限")
    if not tools:
        raise ValueError("服务没有可挂载的工具")
    return tools


async def call_remote(server, tool, arguments):
    try:
        async with _session(server["url"], server["token_env"]) as session:
            result = await session.call_tool(tool["remote_name"], arguments=arguments)
        contents = [item.text for item in result.content if item.type == "text"]
        if not contents and result.structuredContent is not None:
            contents = [json.dumps(result.structuredContent, ensure_ascii=False)]
        text = "\n".join(contents)[:16000]
        token = os.getenv(server["token_env"]) if server["token_env"] else None
        if token:
            text = text.replace(token, "[redacted]")
        return f"error: {text or 'upstream tool failed'}" if result.isError else (
            text or "error: upstream tool returned no text or structured data"
        )
    except Exception:
        return "error: external MCP call failed or timed out"


def call_bridge(name, arguments):
    try:
        response = httpx.post(bridge_url("call"), json={"tool": name, "arguments": arguments},
                              timeout=REMOTE_TIMEOUT + 3, trust_env=False)
        response.raise_for_status()
        return response.json()["result"]
    except (httpx.HTTPError, ValueError, KeyError):
        return "error: Arena MCP bridge unavailable"
