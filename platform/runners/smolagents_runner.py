# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""smolagents runner: ToolCallingAgent with no tools (fair comparison)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, sync_client_kwargs, mcp_url  # noqa: E402
from trace_timing import argument_key, argument_payload, tool_parent  # noqa: E402


def _clean_answer(raw):
    """Small models sometimes emit malformed final_answer tool-call JSON.

    Try strict parse first, then salvage the 'answer' field heuristically.
    """
    import re

    if not isinstance(raw, str):
        return str(raw)
    s = raw.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "answer" in obj:
            return str(obj["answer"])
        return s
    except json.JSONDecodeError:
        pass
    m = re.search(r'"answer"\s*:\s*"(.*)', s, re.DOTALL)
    if m:
        text = m.group(1)
        text = re.sub(r"</?[A-Za-z_][\w.-]*>?\s*$", "", text.strip())
        text = re.sub(r'"\s*}?\s*$', "", text.strip())
        text = text.replace('\\"', '"').replace("\\n", "\n")
        return text.strip()
    return s


def main(cfg, trace):
    from smolagents import OpenAIServerModel, ToolCallingAgent
    from smolagents.agents import ToolOutput

    model = OpenAIServerModel(
        model_id=cfg["model"],
        api_base=cfg["base_url"],
        api_key=cfg["api_key"],
        client_kwargs=sync_client_kwargs(cfg, trace),
    )
    cap = cfg.get("capabilities") or {}
    tools = []
    mcp_client = None
    instructions = cfg.get("system_prompt") or "You are a helpful assistant."
    if cap.get("native_mount"):
        # Native mount: resources enter smolagents' OWN tool registry via
        # its MCPClient, so its tool loop / planning consumes them natively.
        from smolagents import MCPClient

        mcp_client = MCPClient(
            {"url": mcp_url(cfg), "transport": "streamable-http"},
            structured_output=False,
        )
        wanted = set(cap.get("tools") or [])
        if cap.get("skills"):
            wanted.add("load_skill")
        if cap.get("knowledge"):
            wanted.add("search_knowledge")
        tools = [t for t in mcp_client.get_tools()
                 if not wanted or t.name in wanted]
        from capabilities import refresh_registry

        registry = refresh_registry()
        for tool in tools:
            schema = registry.get(tool.name, {}).get("parameters", {})
            if "properties" not in schema:
                continue
            # MCP optional properties must stay optional in SmolAgents.
            # Its adapter represents omitted inputs with the nullable flag.
            required = set(schema.get("required", []))
            for name in set(tool.inputs) - required:
                tool.inputs[name] = {**tool.inputs[name], "nullable": True}
        if cap.get("skills"):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from capabilities import skills_prompt

            sp = skills_prompt(cap["skills"])
            if sp:
                instructions = instructions + "\n\n" + sp
    try:
        framework = cfg.get("framework") or "smolagents"
        traced_names = {tool.name for tool in tools} | {"final_answer"}

        class TracedToolCallingAgent(ToolCallingAgent):
            def process_tool_calls(self, chat_message, memory_step):
                for event in super().process_tool_calls(chat_message, memory_step):
                    if isinstance(event, ToolOutput) and event.tool_call.name in traced_names:
                        observed_at = time.perf_counter()
                        call = event.tool_call
                        arguments = argument_payload(call.arguments)
                        trace.append({"kind": "tool", "framework": framework, "tool": call.name, "call_id": call.id,
                                      "parent_seq": tool_parent(trace, framework, call.name, call.id), "native": True,
                                      "arguments": json.dumps(arguments, ensure_ascii=False)[:200],
                                      "result": event.observation[:400], "elapsed_s": None,
                                      "timing_source": "protocol" if event.is_final_answer else "observed",
                                      "tool_ok": True if event.is_final_answer else None,
                                      "_argument_key": argument_key(arguments), "_observed_at": observed_at,
                                      "_arguments_with_defaults_omitted": arguments})
                    yield event

        agent_type = TracedToolCallingAgent if (cfg.get("middlewares") or {}).get("tracing", True) else ToolCallingAgent
        agent = agent_type(
            tools=tools,
            model=model,
            instructions=instructions,
            max_steps=6 if tools else 3,
            verbosity_level=0,
        )
        raw_answer = agent.run(cfg["task"], reset=True)
        if isinstance(raw_answer, list) and len(raw_answer) == 1 and isinstance(raw_answer[0], dict):
            final_text = raw_answer[0].get("text", "")
            if isinstance(final_text, str) and final_text.startswith("Error in generating final LLM output:"):
                raise RuntimeError(final_text)
        answer = _clean_answer(raw_answer)
    finally:
        if mcp_client is not None:
            try:
                mcp_client.disconnect()
            except Exception:  # noqa: BLE001
                pass
    answer = str(answer or "")
    # Malformed tool calls can exhaust the runner's steps without an answer.
    # Preserve the last non-empty model response when available.
    if not answer.strip():
        for t in reversed(trace):
            if t.get("kind") != "tool":
                prev = (t.get("response_preview") or "").strip()
                if prev:
                    answer = prev
                    break
    tokens = None
    monitor = getattr(agent, "monitor", None)
    if monitor is not None:
        try:
            total_in = getattr(monitor, "total_input_token_count", None)
            total_out = getattr(monitor, "total_output_token_count", None)
            if total_in is not None and total_out is not None:
                tokens = total_in + total_out
        except Exception:  # noqa: BLE001
            pass
    return str(answer), tokens, None


if __name__ == "__main__":
    run_and_emit(main)
