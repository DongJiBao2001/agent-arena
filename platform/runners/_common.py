# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Shared helpers for framework runners.

Protocol: read one JSON object from stdin:
  {"task": str, "model": str, "base_url": str, "api_key": str,
   "system_prompt": str, "middlewares": dict, "framework": str}
Write one JSON object as the LAST line of stdout:
  {"answer": str, "elapsed_s": float, "tokens": int|null,
   "trace": list, "trace_summary": dict, "error": str|null}

All LLM traffic should go through client_kwargs() so the shared
middleware chain (tracing / prompt prefix / token budget) applies
uniformly to every framework.
"""
import json
import os
import sys
import time
from importlib.metadata import PackageNotFoundError, version

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from middleware import (  # noqa: E402
    make_traced_client_kwargs,
    make_sync_client_kwargs,
    summarize_trace,
)
from trace_timing import capture_native, finish_trace, is_model_step  # noqa: E402

SDK_PACKAGES = {
    "baseline": "openai", "agentscope": "agentscope", "langgraph": "langgraph", "crewai": "crewai",
    "smolagents": "smolagents", "pydanticai": "pydantic-ai-slim", "openai_agents": "openai-agents",
    "googleadk": "google-adk", "maf": "agent-framework", "llamaindex": "llama-index-core",
    "metagpt": "metagpt", "jiuwen": "openjiuwen",
}


def read_input():
    return json.loads(sys.stdin.read())


def client_kwargs(cfg, trace):
    """openai.AsyncOpenAI kwargs with the middleware-traced transport."""
    return make_traced_client_kwargs(
        cfg.get("middlewares") or {},
        trace,
        cfg.get("framework") or "unknown",
        cap_cfg=cfg.get("capabilities") or {},
        task=cfg.get("task") or "",
    )


def sync_client_kwargs(cfg, trace):
    """openai.OpenAI kwargs with the middleware-traced sync transport."""
    return make_sync_client_kwargs(
        cfg.get("middlewares") or {},
        trace,
        cfg.get("framework") or "unknown",
        cap_cfg=cfg.get("capabilities") or {},
        task=cfg.get("task") or "",
    )


MCP_URL = "http://127.0.0.1:8011/mcp"


def mcp_url(cfg):
    """Arena MCP endpoint scoped to THIS task's resource selection.

    The selection rides in the query string, so every framework's own
    MCP client sees exactly the selected tools (plus load_skill /
    search_knowledge when skills / knowledge are selected) without any
    per-framework filtering code. Knowledge-base access is pinned to the
    selected kb ids server-side.
    """
    from urllib.parse import urlencode

    if "_runtime_evidence" in cfg:
        cfg["_runtime_evidence"]["mcp_configured"] = True
    cap = cfg.get("capabilities") or {}
    q = {key: ",".join(cap.get(name) or []) for key, name in (
        ("tools", "tools"), ("skills", "skills"), ("kb", "knowledge"),
    )}
    if cap.get("knowledge_ticket"):
        q["knowledge_ticket"] = cap["knowledge_ticket"]
    if cfg.get("trace_capture"):
        q["trace_capture"] = cfg["trace_capture"]
    return os.environ.get("ARENA_MCP_URL", MCP_URL) + "?" + urlencode(q)


def describe_execution(cfg, trace, error):
    cap = cfg.get("capabilities") or {}
    fw = cfg["framework"]
    runtime = cfg["_runtime_evidence"]
    models = [row for row in trace if is_model_step(row)]
    declared = {name for row in models for name in row.get("tools_declared", []) if name}
    central = {name for row in models for name in row.get("central_tools_declared", [])}
    native_names = declared - central
    asked = set(cap.get("tools") or [])
    wanted = bool(asked or cap.get("skills") or cap.get("knowledge"))
    mcp_tools = {row.get("tool") for row in trace if row.get("timing_source") == "mcp"}
    if runtime.get("mcp_configured"):
        mcp_tools.update(tool for tool in asked | {"search_knowledge", "load_skill"}
                         if any(name == tool or name.endswith(("_" + tool, "/" + tool)) for name in native_names))
    confirmed_mcp = bool(mcp_tools)
    prefetch = any(row.get("name") == "knowledge_prefetch" for row in trace)
    central_used = bool(central) or any(row.get("timing_source") == "central" for row in trace)
    egress = central_used or prefetch
    mode = ("mixed" if confirmed_mcp and egress else "native" if confirmed_mcp else "egress" if egress
            else "unverified" if wanted else "none")
    fallback = "native_mcp_unavailable" if cap.get("native_mount") and egress and not confirmed_mcp else None
    retrieval_modes = sorted({source["mode"] for row in trace for source in row.get("knowledge_sources", [])
                              if source.get("mode")})
    generations = {json.dumps(row.get("generation", {}), sort_keys=True) for row in models}
    sdk = SDK_PACKAGES.get(fw, SDK_PACKAGES["maf"] if fw.startswith("maf_") else None)
    sdk_version = runtime.get("sdk_version")
    if sdk:
        try:
            sdk_version = version(sdk)
        except PackageNotFoundError:
            pass
    return {
        "track": "arena_loop" if central_used or (fw == "baseline" and models) else
                 "integrated" if cfg.get("comparison_track") == "integrated" and models else
                 "framework" if models and (mode in {"native", "none"}) else "unverified",
        "resource_mode": mode, "fallback": fallback,
        "tool_loop": "arena" if central_used else "framework" if fw != "baseline" and models else "none",
        "knowledge": ("mcp_and_prefetch" if prefetch and "search_knowledge" in mcp_tools else "prefetch" if prefetch else
                      "mcp" if cap.get("knowledge") and "search_knowledge" in mcp_tools else
                      "unverified" if cap.get("knowledge") else "none"),
        "skills": ("native_files" if runtime.get("native_skill_files") else
                   "mcp_catalog" if cap.get("skills") and "load_skill" in mcp_tools else
                   "prompt_catalog" if cap.get("skills") and egress else
                   "unverified" if cap.get("skills") else "none"),
        "status": "failed" if error else "observed" if models else "unverified",
        "sdk_package": sdk or ("@deepseek-ai/dsh" if fw == "dsh" else None),
        "sdk_version": sdk_version, "python": sys.version.split()[0],
        "mcp_configured": bool(runtime.get("mcp_configured")),
        "retrieval_modes": retrieval_modes,
        "generation_profiles": [json.loads(value) for value in sorted(generations)],
    }


def emit(answer="", elapsed_s=0.0, tokens=None, error=None, steps=None, trace=None, tracing=True, execution=None):
    trace = trace or []
    summary = summarize_trace(trace, tracing)
    print(json.dumps({
        "answer": answer,
        "elapsed_s": round(elapsed_s, 6),
        "tokens": summary["total_tokens"],
        "sdk_tokens": tokens,
        "steps": steps,
        "trace": trace,
        "trace_summary": summary,
        "execution": execution,
        "error": error,
    }, ensure_ascii=False))


def run_and_emit(fn):
    cfg = read_input()
    trace = []
    with capture_native(cfg) as (runtime, capture):
        started = time.perf_counter()
        runtime = dict(runtime, trace_origin=started, _runtime_evidence={})
        answer, tokens, steps, error = "", None, None, None
        try:
            answer, tokens, steps = fn(runtime, trace)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        if capture:
            error = error.replace(capture.name, "[redacted]") if error else None
        trace = finish_trace(trace, started, capture)
        emit(answer=answer, elapsed_s=elapsed, tokens=tokens, steps=steps, error=error, trace=trace,
             execution=describe_execution(runtime, trace, error),
             tracing=(runtime.get("middlewares") or {}).get("tracing", True))
