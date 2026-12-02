# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Shared middleware layer for the Arena platform.

Design borrowed from AgentScope 2.x MiddlewareBase:
- Onion pattern: each middleware wraps the next handler (before/after logic).
- Composable: middlewares are chained in order around the core LLM call.
- Framework-agnostic: interception happens at the HTTP transport layer,
  so ANY framework using an OpenAI-compatible client gets the same abilities.

Built-in middlewares:
- TracingMiddleware   : records every LLM call (latency, tokens, messages)
- PromptPrefixMiddleware : injects extra instructions into the system prompt
- TokenBudgetMiddleware  : caps max output tokens per call
"""
import json
import time
from threading import Lock
from uuid import uuid4

from trace_timing import argument_key, argument_payload, is_model_step, result_key, summarize_trace, timing, tool_ok

_trace_lock = Lock()

def _resolve_httpx():
    """Pick the httpx flavor the local openai SDK expects (v3 uses httpx2)."""
    try:
        import openai
        major = int(openai.__version__.split(".")[0])
    except Exception:  # noqa: BLE001
        major = 1
    if major >= 3:
        try:
            import httpx2 as mod
            return mod
        except ImportError:
            pass
    import httpx as mod
    return mod


httpx = _resolve_httpx()


class MiddlewareBase:
    """Onion-pattern hook around one LLM HTTP call.

    ctx: dict with request payload, framework name, trace list.
    next_handler: async callable() -> httpx.Response
    """

    name = "base"

    async def on_model_call(self, ctx, next_handler):
        return await next_handler()


class TracingMiddleware(MiddlewareBase):
    name = "tracing"

    async def on_model_call(self, ctx, next_handler):
        payload = ctx["payload"]
        msgs = payload.get("messages") or []
        entry = {
            "kind": "model",
            "framework": ctx["framework"],
            "request_id": ctx["request_id"],
            "gateway_attempt": ctx["gateway_attempt"],
            "sdk_stream_requested": ctx["sdk_stream_requested"],
            "central_tools_declared": sorted(ctx.get("central_tools") or []),
            "model": payload.get("model"),
            "generation": {key: payload[key] for key in ("temperature", "top_p", "max_tokens", "max_completion_tokens",
                                                          "seed", "reasoning_effort") if key in payload},
            "n_messages": len(msgs),
            "last_user": _last_text(msgs, "user"),
            "system": _last_text(msgs, "system"),
            # Audit fields: what the FRAMEWORK itself declared/sent, so the
            # resource path (native consumption vs egress injection) can be
            # verified from the trace instead of guessed.
            "tools_declared": [
                (t.get("function") or {}).get("name")
                for t in (payload.get("tools") or [])
                if isinstance(t, dict)
            ],
            "system_total_len": _system_len(msgs),
            "system_all": _system_all(msgs),
        }
        started = time.perf_counter()
        try:
            resp = await next_handler()
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            entry.update(timing(started, time.perf_counter(), "gateway"))
            _append_trace(ctx["trace"], entry)
            raise
        entry.update(timing(started, time.perf_counter(), "gateway"))
        entry["status"] = resp.status_code
        try:
            data = resp.json()
            usage = data.get("usage") or {}
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            total = usage.get("total_tokens")
            if total is None and all(type(value) is int and value >= 0 for value in (prompt, completion)):
                total = prompt + completion
            entry["tokens"] = {
                "prompt": prompt, "completion": completion, "total": total,
            }
            if resp.status_code >= 400 and isinstance(data.get("error"), dict):
                entry["error"] = str(data["error"].get("message") or "")[:300]
            choices = data.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                content = msg.get("content") or ""
                entry["response_preview"] = content[:400]
                entry["tool_calls"] = [
                    {"id": tc.get("id"),
                     "function": {"name": (tc.get("function") or {}).get("name"),
                                  "arguments": (tc.get("function") or {}).get("arguments")}}
                    for tc in (msg.get("tool_calls") or [])
                ]
                entry["finish_reason"] = choices[0].get("finish_reason")
        except Exception:  # noqa: BLE001
            entry["response_preview"] = "(non-JSON or streamed response)"
        _append_trace(ctx["trace"], entry)
        ctx["response_seq"] = entry["seq"]
        return resp


def _append_trace(trace, entry):
    with _trace_lock:
        entry["seq"] = len(trace) + 1
        trace.append(entry)


class PromptPrefixMiddleware(MiddlewareBase):
    name = "prompt_prefix"

    def __init__(self, prefix: str):
        self.prefix = prefix.strip()

    async def on_model_call(self, ctx, next_handler):
        if self.prefix:
            payload = ctx["payload"]
            msgs = payload.get("messages")
            if isinstance(msgs, list):
                sys_msgs = [m for m in msgs if m.get("role") == "system"]
                if sys_msgs:
                    _prepend_text(sys_msgs[0], self.prefix + "\n\n")
                else:
                    msgs.insert(0, {"role": "system", "content": self.prefix})
                ctx["rewritten"] = True
        return await next_handler()


class TokenBudgetMiddleware(MiddlewareBase):
    name = "token_budget"

    def __init__(self, max_tokens: int):
        self.max_tokens = int(max_tokens)

    async def on_model_call(self, ctx, next_handler):
        payload = ctx["payload"]
        cur = payload.get("max_tokens") or payload.get("max_completion_tokens")
        if self.max_tokens > 0 and (cur is None or cur > self.max_tokens):
            payload["max_tokens"] = self.max_tokens
            ctx["rewritten"] = True
        return await next_handler()


class MemoryMiddleware(MiddlewareBase):
    """Long-term memory across runs (AgentScope-style record/retrieve/inject).

    Before: retrieve relevant past conclusions for the task, inject into
    the system prompt (first call of a conversation only).
    After: when a call returns a final text answer (no tool_calls), record
    the (task, answer) pair into the shared memory store.
    """

    name = "memory"

    def __init__(self, cfg):
        if isinstance(cfg, str):
            cfg = {"scope": cfg}
        cfg = cfg or {}
        self.scope = cfg.get("scope") or "global"
        self.top_k = int(cfg.get("top_k") or 3)
        self.write = cfg.get("write", True)

    async def on_model_call(self, ctx, next_handler):
        import memory_store

        payload = ctx["payload"]
        msgs = payload.get("messages") or []
        has_tool_msg = any(m.get("role") == "tool" for m in msgs)
        task = ctx.get("task") or _last_text(msgs, "user") or ""
        if not has_tool_msg and not ctx.get("memory_injected"):
            mp = memory_store.memory_prompt(self.scope, task, self.top_k)
            if mp:
                sys_msgs = [m for m in msgs if m.get("role") == "system"]
                if sys_msgs:
                    _prepend_text(sys_msgs[0], mp + "\n\n")
                else:
                    msgs.insert(0, {"role": "system", "content": mp})
                ctx["memory_injected"] = True
                ctx["rewritten"] = True
        resp = await next_handler()
        if self.write:
            try:
                data = resp.json()
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                content = (msg.get("content") or "").strip()
                if content and not msg.get("tool_calls"):
                    memory_store.record(self.scope, task, content)
                    ctx["memory_written"] = True
            except Exception:  # noqa: BLE001
                pass
        return resp


class ContextWindowMiddleware(MiddlewareBase):
    """Sliding-window context management: keep the message list bounded.

    Keeps system/developer messages + recent complete tool-call groups.
    Older history is dropped from the outgoing payload only (the framework's
    own state is untouched). Optionally summarizes dropped turns into one
    compact note so long conversations degrade gracefully.
    """

    name = "context_window"

    def __init__(self, cfg):
        if isinstance(cfg, (int, float)):
            cfg = {"keep": int(cfg)}
        cfg = cfg or {}
        self.keep = max(2, int(cfg.get("keep") or 12))
        self.summarize = cfg.get("summarize", True)

    async def on_model_call(self, ctx, next_handler):
        payload = ctx["payload"]
        msgs = payload.get("messages")
        if not isinstance(msgs, list):
            return await next_handler()
        control_roles = {"system", "developer"}
        sys_msgs = [m for m in msgs if m.get("role") in control_roles]
        rest = [m for m in msgs if m.get("role") not in control_roles]
        if len(rest) <= self.keep:
            return await next_handler()
        start = len(rest) - self.keep
        # Keep the assistant message and all results for a multi-tool call.
        while start > 0 and rest[start].get("role") == "tool":
            start -= 1
        dropped, kept = rest[:start], rest[start:]
        note = []
        if self.summarize and dropped:
            parts = []
            for m in dropped:
                c = m.get("content")
                if m.get("role") in {"user", "assistant"} and isinstance(c, str) and c.strip():
                    parts.append(f"{m.get('role')}: {c.strip()[:80]}")
            if parts:
                note = [{"role": "user",
                         "content": "# 早前对话摘录\n" + "\n".join(parts[-8:])}]
        payload["messages"] = sys_msgs + note + kept
        ctx["rewritten"] = True
        ctx["context_trimmed"] = len(dropped)
        return await next_handler()


class CapabilityMiddleware(MiddlewareBase):
    """Injects shared capabilities into every framework's first LLM call:

    - tools schema  (so any framework can emit tool_calls; the transport
      tool loop executes them centrally)
    - skills prompt (progressive disclosure, AgentScope style)
    - knowledge     (static RAG: retrieved chunks for the task)
    """

    name = "capabilities"

    def __init__(self, cap_cfg: dict, task: str):
        self.cap = cap_cfg or {}
        self.task = task

    async def on_model_call(self, ctx, next_handler):
        from capabilities import tool_schemas, skills_prompt, knowledge_prompt

        payload = ctx["payload"]
        # Native-mount mode: the framework already received the resources
        # through its own APIs (MCP tools / native skills / native context).
        # The transport layer must NOT re-inject them — only govern/observe.
        if self.cap.get("native_mount"):
            return await next_handler()
        ctx["capabilities"] = self.cap
        tool_names = [name for name in self.cap.get("tools") or [] if name not in {"load_skill", "search_knowledge"}]
        if self.cap.get("skills"):
            tool_names = list(dict.fromkeys(tool_names + ["load_skill"]))
        if tool_names:
            # Merge central tools with any tools the framework declared
            # natively (e.g. smolagents' final_answer). Only the names we
            # add are executed by the central loop; native ones pass
            # through to the framework untouched.
            existing = payload.get("tools") or []
            native_names = {
                (t.get("function") or {}).get("name") for t in existing
            }
            # Follow-up calls (messages already contain tool results):
            # drop central tools to stop native framework loops from
            # re-planning endlessly, but keep native tools.
            has_tool_msg = any(
                m.get("role") == "tool" for m in payload.get("messages") or []
            )
            central = set(tool_names) - native_names
            if has_tool_msg:
                kept = [t for t in existing
                        if (t.get("function") or {}).get("name") not in central]
                if kept:
                    payload["tools"] = kept
                else:
                    payload.pop("tools", None)
                    payload.pop("tool_choice", None)
                ctx["central_tools"] = set()
            else:
                if central:
                    payload["tools"] = existing + tool_schemas(sorted(central))
                    ctx["rewritten"] = True
                ctx["central_tools"] = central

        extra = []
        if self.cap.get("skills"):
            sp = skills_prompt(self.cap["skills"])
            if sp:
                extra.append(sp)
        if self.cap.get("knowledge"):
            started = time.perf_counter()
            kp = ""
            sources = []
            try:
                kp = knowledge_prompt(self.task, self.cap["knowledge"],
                                      top_k=self.cap.get("kb_top_k", 3),
                                      knowledge_ticket=self.cap.get("knowledge_ticket"), evidence=sources)
            finally:
                if ctx.get("tracing"):
                    _append_trace(ctx["trace"], {
                        "kind": "context", "framework": ctx["framework"], "name": "knowledge_prefetch",
                        "knowledge_bases": self.cap["knowledge"], "context_found": bool(kp),
                        "knowledge_sources": sources,
                        **timing(started, time.perf_counter(), "prefetch"),
                    })
            if kp:
                extra.append(kp)
        if extra and not ctx.get("cap_injected"):
            msgs = payload.get("messages")
            if isinstance(msgs, list):
                block = "\n\n".join(extra)
                sys_msgs = [m for m in msgs if m.get("role") == "system"]
                if sys_msgs:
                    _prepend_text(sys_msgs[0], block + "\n\n")
                else:
                    msgs.insert(0, {"role": "system", "content": block})
                ctx["cap_injected"] = True
                ctx["rewritten"] = True
        return await next_handler()


class BenchmarkGenerationMiddleware(MiddlewareBase):
    def __init__(self, generation):
        self.generation = generation

    async def on_model_call(self, ctx, next_handler):
        ctx["payload"].update(self.generation)
        return await next_handler()


def build_chain(mw_cfg: dict, cap_cfg: dict = None, task: str = ""):
    """Compose middleware instances from config dicts (order matters).

    Outer -> inner: memory -> context_window -> capabilities ->
    prompt_prefix -> token_budget -> core tool loop. The transports apply
    tracing separately around each HTTP attempt inside that loop.
    Memory first so recalled conclusions survive context trimming;
    trimming second so injected blocks are never counted as history.
    """
    chain = []
    if mw_cfg.get("memory"):
        chain.append(MemoryMiddleware(mw_cfg["memory"]))
    if mw_cfg.get("context_window"):
        chain.append(ContextWindowMiddleware(mw_cfg["context_window"]))
    if cap_cfg and (cap_cfg.get("tools") or cap_cfg.get("skills") or cap_cfg.get("knowledge")):
        chain.append(CapabilityMiddleware(cap_cfg, task))
    if mw_cfg.get("prompt_prefix"):
        chain.append(PromptPrefixMiddleware(mw_cfg["prompt_prefix"]))
    if mw_cfg.get("max_tokens"):
        chain.append(TokenBudgetMiddleware(mw_cfg["max_tokens"]))
    if mw_cfg.get("benchmark_generation"):
        chain.append(BenchmarkGenerationMiddleware(mw_cfg["benchmark_generation"]))
    if mw_cfg.get("tracing", True):
        chain.append(TracingMiddleware())
    return chain


def sse_response(resp, model=None):
    """Re-encode a complete chat-completion JSON response as an SSE stream.

    Node-based frameworks (e.g. DeepSeek Harness / pi-ai) always request
    stream=true; the middleware chain works on complete JSON, so the proxy
    converts the final response back into OpenAI-style SSE chunks.
    """
    data = resp.json()
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    finish = choice.get("finish_reason") or "stop"
    cid = data.get("id") or "chatcmpl-arena"
    created = data.get("created") or int(time.time())
    model = data.get("model") or model or ""
    base = {"id": cid, "object": "chat.completion.chunk",
            "created": created, "model": model}
    lines = []

    def chunk(delta, fin=None, usage=None):
        c = dict(base)
        c["choices"] = [{"index": 0, "delta": delta, "finish_reason": fin}]
        if usage is not None:
            c["usage"] = usage
        lines.append("data: " + json.dumps(c, ensure_ascii=False))

    delta0 = {"role": "assistant"}
    content = msg.get("content")
    if content:
        delta0["content"] = content
    chunk(delta0)
    # Some streaming clients apply only the first tool delta of each event.
    for index, call in enumerate(msg.get("tool_calls") or []):
        chunk({"tool_calls": [{
            "index": index, "id": call.get("id"), "type": call.get("type") or "function",
            "function": call.get("function") or {},
        }]})
    chunk({}, fin=finish, usage=data.get("usage"))
    lines.append("data: [DONE]")
    body = ("\n\n".join(lines) + "\n\n").encode("utf-8")
    return body


def _stream_reply(response, request, model):
    if response.status_code != 200:
        return response
    try:
        content = sse_response(response, model=model)
    except (ValueError, TypeError, AttributeError, IndexError):
        return response
    removed = {b"content-length", b"content-type", b"content-encoding", b"transfer-encoding"}
    headers = [(key, value) for key, value in response.headers.raw if key.lower() not in removed]
    headers.append((b"content-type", b"text/event-stream"))
    return httpx.Response(200, headers=headers, content=content, request=request)


def _record_native_tools(trace: list, msgs: list, framework: str):
    """Observe native tool results by call ID. The gateway cannot time these."""
    results, declarations = {}, {}
    for message in msgs:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id"):
                    declarations[call["id"]] = call.get("function") or {}
        elif message.get("role") == "tool" and (call_id := message.get("tool_call_id")):
            results[call_id] = (message.get("content") or "", declarations.get(call_id))
    if not results:
        return
    recorded = {(entry.get("parent_seq"), entry.get("call_id")) for entry in trace
                if entry.get("kind") == "tool" and entry.get("framework") == framework}
    observed_at = time.perf_counter()
    processed = set()
    for entry in reversed(list(trace)):
        if not is_model_step(entry) or entry.get("framework") != framework:
            continue
        for tc in entry.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name, args, cid = fn.get("name"), fn.get("arguments"), tc.get("id")
            if not name or name == "final_answer" or cid not in results or cid in processed:
                continue
            result, declaration = results[cid]
            if declaration and (declaration.get("name") != name
                                or argument_key(declaration.get("arguments")) != argument_key(args)):
                continue
            processed.add(cid)
            if (entry.get("seq"), cid) in recorded:
                continue
            if not isinstance(result, str):
                result = json.dumps(result, ensure_ascii=False)
            _append_trace(trace, {
                "kind": "tool", "framework": framework, "tool": name,
                "arguments": str(args)[:200], "result": result[:400],
                "elapsed_s": None, "call_id": cid, "parent_seq": entry.get("seq"),
                "native": True, "timing_source": "observed",
                "tool_ok": None if tool_ok(result) else False,
                "_argument_key": argument_key(args), "_observed_at": observed_at,
            })


class TracedTransport(httpx.AsyncBaseTransport):
    """httpx transport that routes /chat/completions through the middleware chain.

    Non-chat requests (e.g. /models) pass through untouched.
    When shared tools are configured, a central tool loop executes any
    tool_calls the model emits (max 5 rounds) so frameworks without
    native tool support still get identical tool capability.
    """

    def __init__(self, chain, trace, framework, inner=None, tool_loop=False, task=""):
        self.tracer = next((mw for mw in chain if isinstance(mw, TracingMiddleware)), None)
        self.chain = [mw for mw in chain if mw is not self.tracer]
        self.trace = trace
        self.framework = framework
        self.inner = inner or httpx.AsyncHTTPTransport()
        self.tool_loop = tool_loop
        self.task = task

    async def handle_async_request(self, request):
        url = str(request.url)
        if "/chat/completions" not in url or request.method != "POST":
            return await self.inner.handle_async_request(request)
        try:
            payload = json.loads(request.content.decode("utf-8"))
        except Exception:  # noqa: BLE001
            return await self.inner.handle_async_request(request)
        if payload.get("stream"):
            payload["stream"] = False
            ctx_note = "stream->sync"
        else:
            ctx_note = None
        ctx = {
            "payload": payload,
            "trace": self.trace,
            "framework": self.framework,
            "task": self.task,
            "rewritten": False,
            "central_tools": set(),
            "tracing": bool(self.tracer),
            "sdk_stream_requested": bool(ctx_note),
        }
        if self.tracer:
            _record_native_tools(self.trace, payload.get("messages") or [], self.framework)

        async def send_once():
            ctx["request_id"] = uuid4().hex
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers = [(k, v) for k, v in request.headers.raw
                       if k.lower() not in (b"content-length",)]
            headers.append((b"content-length", str(len(body)).encode()))
            new_req = httpx.Request(
                method=request.method, url=request.url,
                headers=headers, content=body,
            )
            # Gateway capacity limits: retry 429 with backoff.
            import asyncio as _aio
            async def send():
                response = await self.inner.handle_async_request(new_req)
                await response.aread()
                return response

            for attempt in range(1, 5):
                ctx["gateway_attempt"] = attempt
                resp = await self.tracer.on_model_call(ctx, send) if self.tracer else await send()
                if resp.status_code != 429 or attempt == 4:
                    return resp
                await _aio.sleep(2.5 * attempt)
            return resp

        async def core():
            resp = await send_once()
            if not self.tool_loop:
                return resp
            for _ in range(5):
                try:
                    data = resp.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    tcs = msg.get("tool_calls") or []
                except Exception:  # noqa: BLE001
                    return resp
                central = ctx.get("central_tools") or set()
                ours = [tc for tc in tcs
                        if (tc.get("function") or {}).get("name") in central]
                if not ours:
                    if self.tracer and self.framework in {"baseline", "metagpt"}:
                        _record_skipped_tools(ctx, tcs)
                    # No central tool requested (native tool or plain text):
                    # hand the response back to the framework.
                    return resp
                payload["messages"].append(msg)
                if self.tracer:
                    _record_skipped_tools(ctx, [call for call in tcs if call not in ours])
                for tc in tcs:
                    fn = tc.get("function") or {}
                    started = time.perf_counter()
                    if fn.get("name") not in central:
                        # Native framework tool (e.g. final_answer): fill a
                        # neutral result so the message history stays valid;
                        # the framework re-plans it on its own side.
                        result = ("This tool is handled by the agent framework. "
                                  "Proceed with the agent's own tool protocol.")
                    else:
                        result, skip_reason = _execute_central_tool(fn, ctx["capabilities"])
                        if self.tracer:
                            _record_central_tool(ctx, tc, result, started, skip_reason)
                    payload["messages"].append({
                        "role": "tool",
                        "tool_call_id": tc.get("id"),
                        "content": result,
                    })
                resp = await send_once()
            return resp

        handler = core
        for mw in reversed(self.chain):
            handler = _wrap(mw, ctx, handler)
        resp = await handler()
        return _stream_reply(resp, request, payload.get("model")) if ctx_note else resp


def _wrap(mw, ctx, next_handler):
    async def call():
        return await mw.on_model_call(ctx, next_handler)
    return call


def _record_central_tool(ctx, call, result, started, skip_reason=None):
    fn = call.get("function") or {}
    _append_trace(ctx["trace"], {
        "kind": "tool",
        "framework": ctx["framework"],
        "tool": fn.get("name"),
        "call_id": call.get("id"),
        "parent_seq": ctx["response_seq"],
        "execution_id": uuid4().hex if skip_reason is None else None,
        "_arguments": argument_payload(fn.get("arguments")),
        "arguments": str(fn.get("arguments"))[:200],
        "result": result[:400],
        "result_digest": result_key(result),
        "tool_ok": not skip_reason and tool_ok(result),
        "skip_reason": skip_reason,
        **timing(started, time.perf_counter(), "skipped" if skip_reason else "central"),
    })


def _record_skipped_tools(ctx, calls):
    declared = {(tool.get("function") or {}).get("name") for tool in ctx["payload"].get("tools") or []}
    for call in calls:
        fn = call.get("function") or {}
        name = fn.get("name")
        _append_trace(ctx["trace"], {
            "kind": "tool", "framework": ctx["framework"], "tool": name, "call_id": call.get("id"),
            "parent_seq": ctx["response_seq"], "arguments": str(fn.get("arguments"))[:200],
            "timing_source": "skipped", "elapsed_s": None, "tool_ok": False,
            "skip_reason": "not_exposed" if name not in declared else "not_dispatched",
            "_observed_at": time.perf_counter(),
        })


def _execute_central_tool(fn, cap_cfg):
    from capabilities import execute_tool

    name = fn.get("name")
    arguments = fn.get("arguments")
    if name == "load_skill":
        try:
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            args = None
        if not isinstance(args, dict) or args.get("name") not in cap_cfg.get("skills", []):
            return "error: skill not selected for this task", "outside_scope"
    return execute_tool(name, arguments), None


class SyncTracedTransport(httpx.BaseTransport):
    """Sync twin of TracedTransport (for sync OpenAI clients)."""

    def __init__(self, chain, trace, framework, inner=None, tool_loop=False, task=""):
        self.tracer = next((mw for mw in chain if isinstance(mw, TracingMiddleware)), None)
        self.chain = [mw for mw in chain if mw is not self.tracer]
        self.trace = trace
        self.framework = framework
        self.inner = inner or httpx.HTTPTransport()
        self.tool_loop = tool_loop
        self.task = task

    def handle_request(self, request):
        import asyncio

        url = str(request.url)
        if "/chat/completions" not in url or request.method != "POST":
            return self.inner.handle_request(request)
        try:
            payload = json.loads(request.content.decode("utf-8"))
        except Exception:  # noqa: BLE001
            return self.inner.handle_request(request)
        if payload.get("stream"):
            payload["stream"] = False
            ctx_note = "stream->sync"
        else:
            ctx_note = None
        ctx = {"payload": payload, "trace": self.trace,
               "framework": self.framework, "task": self.task,
               "rewritten": False, "central_tools": set(), "tracing": bool(self.tracer),
               "sdk_stream_requested": bool(ctx_note)}
        if self.tracer:
            _record_native_tools(self.trace, payload.get("messages") or [], self.framework)

        async def send_once():
            ctx["request_id"] = uuid4().hex
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers = [(k, v) for k, v in request.headers.raw
                       if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode()))
            new_req = httpx.Request(method=request.method, url=request.url,
                                    headers=headers, content=body)
            # Gateway capacity limits: retry 429 with backoff.
            def read_response():
                response = self.inner.handle_request(new_req)
                response.read()
                return response

            async def send():
                return await asyncio.to_thread(read_response)

            for attempt in range(1, 5):
                ctx["gateway_attempt"] = attempt
                resp = await self.tracer.on_model_call(ctx, send) if self.tracer else await send()
                if resp.status_code != 429 or attempt == 4:
                    return resp
                await asyncio.sleep(2.5 * attempt)
            return resp

        async def core():
            resp = await send_once()
            if not self.tool_loop:
                return resp
            for _ in range(5):
                try:
                    data = resp.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    tcs = msg.get("tool_calls") or []
                except Exception:  # noqa: BLE001
                    return resp
                central = ctx.get("central_tools") or set()
                ours = [tc for tc in tcs
                        if (tc.get("function") or {}).get("name") in central]
                if not ours:
                    if self.tracer and self.framework in {"baseline", "metagpt"}:
                        _record_skipped_tools(ctx, tcs)
                    return resp
                payload["messages"].append(msg)
                if self.tracer:
                    _record_skipped_tools(ctx, [call for call in tcs if call not in ours])
                for tc in tcs:
                    fn = tc.get("function") or {}
                    started = time.perf_counter()
                    if fn.get("name") not in central:
                        result = ("This tool is handled by the agent framework. "
                                  "Proceed with the agent's own tool protocol.")
                    else:
                        result, skip_reason = _execute_central_tool(fn, ctx["capabilities"])
                        if self.tracer:
                            _record_central_tool(ctx, tc, result, started, skip_reason)
                    payload["messages"].append({
                        "role": "tool",
                        "tool_call_id": tc.get("id"),
                        "content": result,
                    })
                resp = await send_once()
            return resp

        handler = core
        for mw in reversed(self.chain):
            handler = _wrap(mw, ctx, handler)
        resp = asyncio.run(handler())
        return _stream_reply(resp, request, payload.get("model")) if ctx_note else resp


def _prepend_text(msg, prefix):
    """Prepend text to a message content (str or content-block list)."""
    c = msg.get("content")
    if isinstance(c, str):
        msg["content"] = prefix + c
    elif isinstance(c, list):
        for b in c:
            if isinstance(b, dict) and b.get("type") == "text":
                b["text"] = prefix + (b.get("text") or "")
                return
        c.insert(0, {"type": "text", "text": prefix.rstrip()})
    else:
        msg["content"] = prefix.rstrip()


def _last_text(msgs, role):
    for m in reversed(msgs):
        if m.get("role") == role:
            c = m.get("content")
            if isinstance(c, str):
                return c[:300]
            if isinstance(c, list):
                texts = [b.get("text", "") for b in c if isinstance(b, dict)]
                return " ".join(texts)[:300]
    return None


def _system_len(msgs):
    """Total characters across ALL system messages (not just the last)."""
    total = 0
    for m in msgs:
        if m.get("role") != "system":
            continue
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        elif isinstance(c, list):
            total += sum(len(b.get("text", "") or "")
                         for b in c if isinstance(b, dict))
    return total


def _system_all(msgs):
    """Every system message in full (bounded), so injected blocks AND the
    framework's own persona are both visible regardless of position.
    The single-message `system` preview truncates at 300 chars and only
    shows the LAST system message; a head+tail excerpt would also hide
    anything sitting in the middle (e.g. smolagents renders the persona
    after its tool catalogue).
    """
    out = []
    for m in msgs:
        if m.get("role") != "system":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(b.get("text", "") or "" for b in c if isinstance(b, dict))
        if not isinstance(c, str):
            continue
        out.append(c[:6000])
    return out


def make_traced_client_kwargs(mw_cfg: dict, trace: list, framework: str,
                              timeout: float = 180, cap_cfg: dict = None, task: str = ""):
    """Return kwargs for openai.AsyncOpenAI(**kwargs) with traced transport."""
    chain = build_chain(mw_cfg or {}, cap_cfg, task)
    tool_loop = bool(cap_cfg and (cap_cfg.get("tools") or cap_cfg.get("skills"))
                     and not cap_cfg.get("native_mount"))
    return {
        "http_client": httpx.AsyncClient(
            transport=TracedTransport(chain, trace, framework, tool_loop=tool_loop, task=task),
            timeout=timeout,
        )
    }


def make_sync_client_kwargs(mw_cfg: dict, trace: list, framework: str,
                            timeout: float = 180, cap_cfg: dict = None, task: str = ""):
    """Return kwargs for openai.OpenAI(**kwargs) with traced sync transport."""
    chain = build_chain(mw_cfg or {}, cap_cfg, task)
    tool_loop = bool(cap_cfg and (cap_cfg.get("tools") or cap_cfg.get("skills"))
                     and not cap_cfg.get("native_mount"))
    return {
        "http_client": httpx.Client(
            transport=SyncTracedTransport(chain, trace, framework, tool_loop=tool_loop, task=task),
            timeout=timeout,
        )
    }
