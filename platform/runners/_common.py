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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from middleware import (  # noqa: E402
    make_traced_client_kwargs,
    make_sync_client_kwargs,
    summarize_trace,
)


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

    cap = cfg.get("capabilities") or {}
    q = {key: ",".join(cap.get(name) or []) for key, name in (
        ("tools", "tools"), ("skills", "skills"), ("kb", "knowledge"),
    )}
    if cap.get("knowledge_ticket"):
        q["knowledge_ticket"] = cap["knowledge_ticket"]
    return os.environ.get("ARENA_MCP_URL", MCP_URL) + "?" + urlencode(q)


def emit(answer="", elapsed_s=0.0, tokens=None, error=None, steps=None, trace=None):
    trace = trace or []
    summary = summarize_trace(trace)
    print(json.dumps({
        "answer": answer,
        "elapsed_s": round(elapsed_s, 2),
        "tokens": summary["total_tokens"],
        "sdk_tokens": tokens,
        "steps": steps,
        "trace": trace,
        "trace_summary": summary,
        "error": error,
    }, ensure_ascii=False))


def run_and_emit(fn):
    cfg = read_input()
    trace = []
    t0 = time.time()
    try:
        answer, tokens, steps = fn(cfg, trace)
        emit(answer=answer, elapsed_s=time.time() - t0, tokens=tokens,
             steps=steps, trace=trace)
    except Exception as e:  # noqa: BLE001
        emit(elapsed_s=time.time() - t0, error=f"{type(e).__name__}: {e}", trace=trace)
