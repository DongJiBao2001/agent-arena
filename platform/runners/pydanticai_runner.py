# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""PydanticAI runner: plain Agent, no tools (fair comparison)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, mcp_url  # noqa: E402


def main(cfg, trace):
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    model = OpenAIChatModel(
        cfg["model"],
        provider=OpenAIProvider(base_url=cfg["base_url"], api_key=cfg["api_key"],
                                http_client=client_kwargs(cfg, trace)["http_client"]),
    )
    cap = cfg.get("capabilities") or {}
    system_prompt = cfg.get("system_prompt") or "You are a helpful assistant."
    toolsets = []
    if cap.get("native_mount"):
        from pydantic_ai.mcp import MCPToolset

        toolsets.append(MCPToolset(mcp_url(cfg)))
        if cap.get("skills"):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from capabilities import skills_prompt

            sp = skills_prompt(cap["skills"])
            if sp:
                system_prompt = system_prompt + "\n\n" + sp
    agent = Agent(
        model,
        system_prompt=system_prompt,
        toolsets=toolsets,
    )
    result = agent.run_sync(cfg["task"])
    answer = str(result.output)
    tokens = None
    try:
        usage = result.usage()
        tokens = usage.total_tokens
    except Exception:  # noqa: BLE001
        pass
    return answer, tokens, None


if __name__ == "__main__":
    run_and_emit(main)
