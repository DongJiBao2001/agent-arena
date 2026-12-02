# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""OpenAI Agents SDK runner: Agent + Runner, no tools, tracing disabled."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, mcp_url  # noqa: E402


def main(cfg, trace):
    from agents import (
        Agent,
        AsyncOpenAI,
        OpenAIChatCompletionsModel,
        Runner,
        set_tracing_disabled,
    )

    set_tracing_disabled(True)
    client = AsyncOpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=180,
                         **client_kwargs(cfg, trace))
    cap = cfg.get("capabilities") or {}
    instructions = cfg.get("system_prompt") or "You are a helpful assistant."
    mcp_servers = []
    if cap.get("native_mount"):
        from agents.mcp import MCPServerStreamableHttp

        mcp_servers.append(MCPServerStreamableHttp(
            params={"url": mcp_url(cfg)},
            cache_tools_list=True,
            name="arena",
        ))
        if cap.get("skills"):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from capabilities import skills_prompt

            sp = skills_prompt(cap["skills"])
            if sp:
                instructions = instructions + "\n\n" + sp
    agent = Agent(
        name="BenchAgent",
        instructions=instructions,
        model=OpenAIChatCompletionsModel(model=cfg["model"], openai_client=client),
        mcp_servers=mcp_servers,
    )

    async def go():
        for s in mcp_servers:
            await s.connect()
        try:
            return await Runner.run(agent, cfg["task"])
        finally:
            for s in mcp_servers:
                try:
                    await s.cleanup()
                except Exception:  # noqa: BLE001
                    pass

    result = asyncio.run(go())
    answer = str(result.final_output)
    tokens = None
    try:
        usage = result.context_wrapper.usage
        tokens = usage.total_tokens
    except Exception:  # noqa: BLE001
        pass
    return answer, tokens, None


if __name__ == "__main__":
    run_and_emit(main)
