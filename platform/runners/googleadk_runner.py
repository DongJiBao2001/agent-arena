# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Google ADK runner: LlmAgent via LiteLlm bridge to OpenAI-compatible gateway."""
import asyncio
import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, sync_client_kwargs, mcp_url  # noqa: E402
import litellm as _litellm  # noqa: E402


def main(cfg, trace):
    from google.adk.agents import Agent as AdkAgent
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    _litellm.client_session = sync_client_kwargs(cfg, trace)["http_client"]
    _litellm.aclient_session = client_kwargs(cfg, trace)["http_client"]
    model = LiteLlm(
        model="openai/" + cfg["model"],
        api_base=cfg["base_url"],
        api_key=cfg["api_key"],
    )
    cap = cfg.get("capabilities") or {}
    instruction = cfg.get("system_prompt") or "You are a helpful assistant."
    tools = []
    if cap.get("native_mount"):
        from google.adk.tools.mcp_tool.mcp_toolset import (
            McpToolset,
            StreamableHTTPConnectionParams,
        )

        tools.append(McpToolset(
            connection_params=StreamableHTTPConnectionParams(
                url=mcp_url(cfg),
            ),
        ))
        if cap.get("skills"):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from capabilities import skills_prompt

            sp = skills_prompt(cap["skills"])
            if sp:
                instruction = instruction + "\n\n" + sp
    agent = AdkAgent(
        name="bench_agent",
        model=model,
        instruction=instruction,
        tools=tools,
    )
    runner = InMemoryRunner(agent=agent, app_name="arena")

    async def go():
        session = await runner.session_service.create_session(
            app_name="arena", user_id="bench"
        )
        parts = []
        tokens = None
        msg = types.Content(role="user", parts=[types.Part(text=cfg["task"])])
        async for event in runner.run_async(
            user_id="bench", session_id=session.id, new_message=msg
        ):
            if event.content and event.content.parts:
                for p in event.content.parts:
                    if p.text and not p.thought and event.is_final_response():
                        parts.append(p.text)
            um = getattr(event, "usage_metadata", None)
            if um is not None:
                tokens = getattr(um, "total_token_count", None) or tokens
        return "\n".join(parts), tokens

    answer, tokens = asyncio.run(go())
    return answer, tokens, None


if __name__ == "__main__":
    run_and_emit(main)
