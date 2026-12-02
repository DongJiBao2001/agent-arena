# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""LlamaIndex runner: AgentWorkflow single ReActAgent, no tools."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, sync_client_kwargs, mcp_url  # noqa: E402


def main(cfg, trace):
    from llama_index.core.agent.workflow import AgentWorkflow
    from llama_index.llms.openai_like import OpenAILike

    llm = OpenAILike(
        model=cfg["model"],
        api_base=cfg["base_url"],
        api_key=cfg["api_key"],
        timeout=180,
        is_chat_model=True,
        is_function_calling_model=True,
        context_window=32768,
        http_client=sync_client_kwargs(cfg, trace)["http_client"],
        async_http_client=client_kwargs(cfg, trace)["http_client"],
        system_prompt=cfg.get("system_prompt") or "You are a helpful assistant.",
    )
    cap = cfg.get("capabilities") or {}
    system_prompt = cfg.get("system_prompt") or "You are a helpful assistant."
    tools = []
    if cap.get("native_mount"):
        from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

        async def _load():
            client = BasicMCPClient(mcp_url(cfg))
            spec = McpToolSpec(client=client)
            return await spec.to_tool_list_async()

        tools = asyncio.run(_load())
        if cap.get("skills"):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from capabilities import skills_prompt

            sp = skills_prompt(cap["skills"])
            if sp:
                system_prompt = system_prompt + "\n\n" + sp
    workflow = AgentWorkflow.from_tools_or_functions(
        tools,
        llm=llm,
        system_prompt=system_prompt,
        timeout=180,
    )

    async def go():
        handler = workflow.run(user_msg=cfg["task"], max_iterations=6)
        return await handler

    result = asyncio.run(go())
    answer = str(result.response) if hasattr(result, "response") else str(result)
    if answer.startswith("assistant:"):
        answer = answer[len("assistant:"):].strip()
    # FunctionAgent may end with an empty tool round ("user: None");
    # fall back to the last non-empty LLM response captured in the trace.
    if not answer or answer in ("user: None", "None"):
        for t in reversed(trace):
            prev = (t.get("response_preview") or "").strip()
            if prev:
                answer = prev
                break
    return answer, None, None


if __name__ == "__main__":
    run_and_emit(main)
