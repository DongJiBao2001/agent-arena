# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""LangGraph runner: prebuilt ReAct agent, no tools (fair comparison)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, sync_client_kwargs, mcp_url  # noqa: E402


def main(cfg, trace):
    import asyncio

    from langchain_openai import ChatOpenAI
    from langgraph.prebuilt import create_react_agent

    llm = ChatOpenAI(
        model=cfg["model"],
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        timeout=180,
        http_async_client=client_kwargs(cfg, trace)["http_client"],
        http_client=sync_client_kwargs(cfg, trace)["http_client"],
    )
    cap = cfg.get("capabilities") or {}
    tools = []
    prompt = cfg.get("system_prompt") or "You are a helpful assistant."
    if cap.get("native_mount"):
        # Native mount: MCP tools become LangChain tools inside the ReAct
        # graph, so LangGraph's own routing/planning consumes them.
        from langchain_mcp_adapters.client import MultiServerMCPClient

        async def _load():
            c = MultiServerMCPClient({
                "arena": {"url": mcp_url(cfg),
                          "transport": "streamable_http"},
            })
            return await c.get_tools()

        all_tools = asyncio.run(_load())
        wanted = set(cap.get("tools") or [])
        if cap.get("skills"):
            wanted.add("load_skill")
        if cap.get("knowledge"):
            wanted.add("search_knowledge")
        tools = [t for t in all_tools if not wanted or t.name in wanted]
        if cap.get("skills"):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from capabilities import skills_prompt

            sp = skills_prompt(cap["skills"])
            if sp:
                prompt = prompt + "\n\n" + sp
    graph = create_react_agent(llm, tools=tools, prompt=prompt)
    if cap.get("native_mount"):
        # MCP-backed tools are async-only; run the graph asynchronously.
        result = asyncio.run(graph.ainvoke({"messages": [("user", cfg["task"])]}))
    else:
        result = graph.invoke({"messages": [("user", cfg["task"])]})
    msgs = result["messages"]
    answer = msgs[-1].content
    if isinstance(answer, list):
        answer = "\n".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in answer
        )
    tokens = 0
    for m in msgs:
        um = getattr(m, "usage_metadata", None)
        if um:
            tokens += um.get("total_tokens", 0)
    return answer, tokens or None, len(msgs)


if __name__ == "__main__":
    run_and_emit(main)
