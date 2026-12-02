# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""DeepSeek Harness (dsh) runner — framework #13.

dsh is a Node/TypeScript agent harness ("everything is a plugin", Cordis).
It cannot load our Python httpx transport directly, so this runner bridges
it through a local LLM proxy:

  dsh (Node, headless profile)
    -> http://127.0.0.1:<port>/v1  (local aiohttp proxy, this process)
      -> shared middleware chain (TracedTransport: trace/prompt/memory/
         context/capabilities, central tool loop)
        -> real gateway

The runner writes an arena patch (cordis.patch.yml) into an isolated
DSH_HOME, points dsh's pi-ai adapter at the proxy via env vars, runs
`dsh --profile headless --json`, and converts the NDJSON event stream
into the platform trace format. Token accounting is recovered from the
plain-text session JSONL (assistant/message events carry usage).
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import mcp_url, run_and_emit  # noqa: E402
from trace_timing import argument_key, timing, tool_ok, tool_parent  # noqa: E402

PLATFORM = Path(__file__).resolve().parent.parent
DSH_RT = PLATFORM / "dsh-runtime"
DSH_BIN = DSH_RT / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _start_proxy(cfg, trace, port):
    """Thread running an aiohttp proxy -> TracedTransport -> gateway."""
    import asyncio

    import aiohttp
    from aiohttp import web

    sys.path.insert(0, str(PLATFORM))
    from middleware import TracedTransport, build_chain, httpx, sse_response

    mw_cfg = cfg.get("middlewares") or {}
    cap_cfg = cfg.get("capabilities") or {}
    chain = build_chain(mw_cfg, cap_cfg, cfg.get("task") or "")
    tool_loop = bool((cap_cfg.get("tools") or cap_cfg.get("skills"))
                     and not cap_cfg.get("native_mount"))
    transport = TracedTransport(chain, trace, cfg.get("framework") or "dsh",
                                tool_loop=tool_loop, task=cfg.get("task") or "")
    real_base = cfg["base_url"].rstrip("/")
    api_key = cfg["api_key"]

    async def handle(request):
        body = await request.read()
        path = request.path_qs
        if path.startswith("/v1"):
            path = path[3:] or "/"
        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in ("host", "content-length",
                                        "accept-encoding", "connection")}
        headers["Authorization"] = "Bearer " + api_key
        req = httpx.Request(request.method, real_base + path,
                            headers=headers, content=body)
        resp = await transport.handle_async_request(req)
        await resp.aread()
        # pi-ai always streams; the chain returns complete JSON, so
        # re-encode chat completions as SSE for the Node client.
        wants_stream = False
        if "/chat/completions" in path and request.method == "POST":
            try:
                wants_stream = bool(json.loads(body).get("stream"))
            except Exception:  # noqa: BLE001
                pass
        if wants_stream and resp.status_code == 200:
            try:
                sse = sse_response(resp)
                return web.Response(status=200, body=sse,
                                    content_type="text/event-stream",
                                    headers={"Cache-Control": "no-cache"})
            except Exception:  # noqa: BLE001
                pass
        out_headers = {k: v for k, v in resp.headers.items()
                       if k.lower() not in ("content-length", "content-encoding",
                                            "transfer-encoding", "connection")}
        return web.Response(status=resp.status_code, body=resp.content,
                            headers=out_headers)

    ready = threading.Event()
    err_box = []

    def serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_route("*", "/{tail:.*}", handle)
        runner = web.AppRunner(app)
        try:
            loop.run_until_complete(runner.setup())
            site = web.TCPSite(runner, "127.0.0.1", port)
            loop.run_until_complete(site.start())
            ready.set()
            loop.run_forever()
        except Exception as e:  # noqa: BLE001
            err_box.append(e)
            ready.set()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    ready.wait(10)
    if err_box:
        raise RuntimeError(f"proxy failed: {err_box[0]}")
    return t


def _setup_home(cfg, port, run_dir):
    home = run_dir / "home"
    prof = home / "profiles" / "headless"
    prof.mkdir(parents=True, exist_ok=True)
    (prof / "package.json").write_text(json.dumps({
        "name": "dsh-profile-headless", "private": True, "dependencies": {},
        "dsh": {"profile": {"bundles": [
            "@deepseek-ai/dsh-base", "@deepseek-ai/dsh-headless"]}},
    }), encoding="utf-8")
    env = dict(os.environ)
    env.pop("ARENA_GATEWAY_KEY", None)
    env.pop("ARENA_BENCHMARK_MODEL_KEY", None)
    patch = (DSH_RT / "arena.patch.yml").read_text(encoding="utf-8")
    cap_cfg = cfg.get("capabilities") or {}
    if cap_cfg.get("native_mount"):
        # Native mount: dsh's OWN mcp-client plugin consumes the shared
        # arena MCP server (tools/knowledge), and its OWN skill-filesystem
        # provider discovers the selected platform skills (catalog +
        # progressive load via tool-skill). Only the chosen skills are
        # copied into an isolated root so selection stays per-task.
        skills_root = run_dir / "skills"
        skills_root.mkdir(exist_ok=True)
        wanted = cap_cfg.get("skills") or []
        for d in sorted((PLATFORM / "skills").iterdir()):
            if d.is_dir() and d.name in wanted:
                shutil.copytree(d, skills_root / d.name, dirs_exist_ok=True)
        cfg["_runtime_evidence"]["native_skill_files"] = any(skills_root.iterdir())
        env["ARENA_SKILLS_DIR"] = str(skills_root)
        env["ARENA_MCP_URL"] = mcp_url(cfg)
        patch += """
# --- native resource mount (arena) ---
- insert:
    - id: arena-mcp
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: arena
        transport: streamable-http
        url: !!js process.env.ARENA_MCP_URL
        failOnStartupError: true
        startupTimeoutMs: 30000

- id: skill-filesystem
  config:
    includeDefaultRoots: false
    customSkillDirs:
      - !!js process.env.ARENA_SKILLS_DIR
"""
    (prof / "cordis.patch.yml").write_text(patch, encoding="utf-8")
    env.update({
        "DSH_HOME": str(home),
        "DSH_TELEMETRY_DISABLED": "1",
        "DSH_PERMISSION_MODE": "workspace-write",
        "ARENA_PROXY_URL": f"http://127.0.0.1:{port}/v1",
        "ARENA_API_KEY": "arena-local",
        "ARENA_MODEL": cfg["model"],
        "ARENA_SYSTEM_PROMPT": cfg.get("system_prompt") or "",
    })
    return home, env


def _read_session_metrics(home):
    """Read usage and matching tool dispatch/commit events from session JSONL.

    Session dir names embed the full workspace cwd, which easily exceeds
    the Windows MAX_PATH limit; use the \\\\?\\ long-path prefix.
    """
    total = 0
    found = False
    spans = {}
    ambiguous = set()
    root = str(Path(home).resolve() / "sessions")
    if os.name == "nt":
        root = "\\\\?\\" + root
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if not name.endswith(".jsonl"):
                continue
            p = os.path.join(dirpath, name)
            try:
                with open(p, encoding="utf-8", errors="replace") as file:
                    lines = file.readlines()
            except OSError:
                continue
            dispatches = {}
            for line in lines:
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event_type = ev.get("type")
                data = ev.get("data") or {}
                if event_type == "assistant/message":
                    u = data.get("usage") or {}
                    if u:
                        found = True
                        total += u.get("totalTokens") or (
                            (u.get("inputTokens") or 0) + (u.get("outputTokens") or 0))
                elif event_type == "tool/call":
                    dispatches[ev.get("seq")] = (data.get("callId"), ev.get("time"))
                elif event_type == "tool/result" and ev.get("surfaceOp") == "append":
                    call_id = (data.get("message") or {}).get("toolCallId")
                    sources = ev.get("sourceEventSeqs") or []
                    if len(sources) != 1 or sources[0] not in dispatches:
                        continue
                    dispatched_id, started = dispatches[sources[0]]
                    ended = ev.get("time")
                    if not call_id or dispatched_id != call_id or type(started) is not int or type(ended) is not int or ended < started:
                        continue
                    if call_id in spans:
                        ambiguous.add(call_id)
                    spans[call_id] = (started, ended)
    return (total if found else None), {key: value for key, value in spans.items() if key not in ambiguous}


def _events_to_trace(events, llm_trace, framework, spans, clock, finished):
    """Match headless results to durable session events by call ID."""
    results = {event["callId"]: event for event in events
               if event.get("type") == "tool_result" and event.get("callId")}
    existing = {entry.get("call_id"): entry for entry in llm_trace
                if entry.get("timing_source") == "observed"}
    observed = []
    wall_ms, monotonic = clock
    for event in events:
        if event.get("type") != "tool_call" or event.get("callId") not in results:
            continue
        call_id = event["callId"]
        result = results[call_id]
        text = str(result.get("result") or "")
        entry = {
            "kind": "tool", "tool": event.get("tool"), "call_id": call_id, "framework": framework,
            "arguments": json.dumps(event.get("input"), ensure_ascii=False)[:200],
            "_argument_key": argument_key(event.get("input")),
            "result": text[:400], "tool_ok": result.get("status") == "completed" and tool_ok(text),
            "elapsed_s": None, "native": True, "timing_source": "sdk",
        }
        if call_id in spans:
            started, ended = (monotonic + (stamp - wall_ms) / 1000 for stamp in spans[call_id])
            if monotonic <= started <= ended <= finished:
                entry.update(timing(started, ended, "sdk"), timing_basis="dsh-session")
        if call_id in existing:
            existing[call_id].update(entry)
        else:
            entry["parent_seq"] = tool_parent(llm_trace, framework, event.get("tool"), call_id)
            observed.append(entry)
    return llm_trace + observed


def main(cfg, llm_trace):
    if not DSH_BIN.exists():
        raise RuntimeError("dsh not installed (platform/dsh-runtime)")
    package = json.loads((DSH_BIN.parent.parent / "package.json").read_text(encoding="utf-8"))
    cfg["_runtime_evidence"]["sdk_version"] = package.get("version")
    port = _free_port()
    _start_proxy(cfg, llm_trace, port)

    # Short run dir: session log paths embed the cwd and Windows caps
    # paths at 260 chars without the long-path prefix.
    run_dir = DSH_RT / "r" / (str(int(time.time() * 1000))[-8:] + str(os.getpid())[-4:])
    run_dir.mkdir(parents=True, exist_ok=True)
    ws = run_dir / "w"
    ws.mkdir(exist_ok=True)
    home, env = _setup_home(cfg, port, run_dir)

    cmd = ["node", str(DSH_BIN), "--profile", "headless", "--json",
           "--permission-mode", "workspace-write",
           "--approval-policy", "never", "-"]
    before = time.perf_counter()
    wall_ms = time.time_ns() / 1_000_000
    clock = wall_ms, (before + time.perf_counter()) / 2
    proc = subprocess.run(
        cmd, input=cfg["task"].encode("utf-8"),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=str(ws), env=env, timeout=240,
    )
    finished = time.perf_counter()
    events = []
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    tokens, spans = _read_session_metrics(home)
    if (cfg.get("middlewares") or {}).get("tracing", True):
        llm_trace[:] = _events_to_trace(events, llm_trace, cfg.get("framework") or "dsh", spans, clock, finished)
    final = next((e for e in reversed(events) if e.get("type") == "final"), None)
    err_ev = next((e for e in events if e.get("type") == "error"), None)
    if proc.returncode != 0 or final is None:
        detail = (err_ev or {}).get("message") or \
            proc.stderr.decode("utf-8", errors="replace")[-600:]
        raise RuntimeError(f"dsh exit {proc.returncode}: {detail}")
    answer = final.get("text") or ""
    reason = final.get("reason") or {}
    if reason.get("kind") not in (None, "completed") and not answer:
        raise RuntimeError(f"dsh turn ended: {reason}")

    if tokens is None:
        tokens = sum((t.get("tokens") or {}).get("total") or 0
                     for t in llm_trace) or None
    return answer, tokens, None


if __name__ == "__main__":
    run_and_emit(main)
