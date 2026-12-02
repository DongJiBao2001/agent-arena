# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""openJiuwen (jiuwencore) runner: ReActAgent with shared traced transport.

openjiuwen 0.1.x uses the official core API:
  ReActAgent(card=AgentCard(...)).configure(ReActAgentConfig(...))
  result = await agent.invoke({"query": task})  -> {"output", "result_type"}

Injection point: OpenAIModelClient keeps a CLASS-level AsyncOpenAI cache
(`_client_cache`) keyed by (api_key, base_url, verify_ssl, ssl_cert).
We pre-seed that cache with our middleware-traced client so every LLM
call goes through the shared chain (trace / capabilities / tool loop).
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, mcp_url  # noqa: E402


def main(cfg, trace):
    from openai import AsyncOpenAI
    from openjiuwen.core.foundation.llm.model import Model
    from openjiuwen.core.foundation.llm.model_clients.openai_model_client import (
        OpenAIModelClient,
    )
    from openjiuwen.core.foundation.llm.schema.config import (
        ModelClientConfig,
        ModelRequestConfig,
    )
    from openjiuwen.core.single_agent import AgentCard, ReActAgent, ReActAgentConfig

    client_cfg = ModelClientConfig(
        client_provider="OpenAI",
        api_key=cfg["api_key"],
        api_base=cfg["base_url"],
        verify_ssl=True,
        timeout=180,
    )
    model_cfg = ModelRequestConfig(model_name=cfg["model"])

    # Pre-seed the shared client cache with the traced AsyncOpenAI client.
    traced = AsyncOpenAI(
        api_key=cfg["api_key"], base_url=cfg["base_url"],
        timeout=180, max_retries=0, **client_kwargs(cfg, trace),
    )
    key = OpenAIModelClient.connection_key(client_cfg)
    OpenAIModelClient._client_cache[key] = traced

    model = Model(model_client_config=client_cfg, model_config=model_cfg)

    cap = cfg.get("capabilities") or {}
    # The skill catalog must be part of the prompt template BEFORE
    # agent.configure(config): configure() snapshots the template, so a
    # later configure_prompt_template() call never reaches the request.
    persona = cfg.get("system_prompt") or "You are a helpful assistant."
    if cap.get("native_mount") and cap.get("skills"):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from capabilities import skills_prompt

        sp = skills_prompt(cap["skills"])
        if sp:
            persona = persona + "\n\n" + sp

    config = (
        ReActAgentConfig()
        .configure_model_client(
            provider="OpenAI",
            api_key=cfg["api_key"],
            api_base=cfg["base_url"],
            model_name=cfg["model"],
            verify_ssl=True,
        )
        .configure_prompt_template([
            {"role": "system", "content": persona},
        ])
        .configure_max_iterations(5)
    )
    agent = ReActAgent(
        card=AgentCard(id="arena_jiuwen", name="ArenaBench", description="benchmark agent")
    ).configure(config)
    agent.set_llm(model)

    mcp_cfg = None
    if cap.get("native_mount"):
        from openjiuwen.core.foundation.tool import McpServerConfig

        mcp_cfg = McpServerConfig(
            server_name="arena",
            server_path=mcp_url(cfg),
            client_type="streamable-http",
        )
        agent.ability_manager.add(mcp_cfg)

    async def go():
        if mcp_cfg is not None:
            # list_tool_info() reads MCP tools from Runner.resource_mgr,
            # so register the server there before the ReAct loop collects
            # tools. Must run in the SAME loop as invoke (MCP session is
            # loop-bound; a separate asyncio.run would close the transport).
            from openjiuwen.core.runner.runner import Runner

            await Runner.resource_mgr.add_mcp_server(mcp_cfg, tag=agent.card.id)
        return await agent.invoke({"query": cfg["task"]})

    result = asyncio.run(go())
    answer = str((result or {}).get("output") or "")
    # ReAct loop may end without a final answer payload; fall back to the
    # last non-empty LLM response captured by the trace.
    if not answer.strip():
        for t in reversed(trace):
            if t.get("kind") != "tool":
                prev = (t.get("response_preview") or "").strip()
                if prev:
                    answer = prev
                    break
    return answer, None, None


if __name__ == "__main__":
    run_and_emit(main)