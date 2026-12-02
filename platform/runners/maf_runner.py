# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Microsoft Agent Framework runner: OpenAIChatClient.as_agent, no tools."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, mcp_url  # noqa: E402


def create_client(cfg, trace):
    from agent_framework_openai import OpenAIChatCompletionClient

    from openai import AsyncOpenAI
    return OpenAIChatCompletionClient(
        model=cfg["model"],
        async_client=AsyncOpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"],
                                 timeout=180, **client_kwargs(cfg, trace)),
    )


async def create_reimbursement_specialists(cfg, trace, stack):
    from agent_framework import MCPStreamableHTTPTool
    from capabilities import skills_prompt

    cap = cfg["capabilities"]
    if not cap.get("native_mount"):
        raise ValueError("Reimbursement specialists require native MCP")
    skills = cap.get("skills") or []
    roles = (
        ("Calculator", "Calculate the reimbursement amount using the calculator tool.",
         {"tools": cap["tools"]}, ""),
        ("Policy", "Use the knowledge search tool to verify the applicable policy and report the evidence.",
         {"skills": skills, "knowledge": cap["knowledge"]}, skills_prompt(skills) if skills else ""),
    )
    participants = []
    for name, description, resources, extra in roles:
        tool = await stack.enter_async_context(MCPStreamableHTTPTool(
            name=f"arena_{name.lower()}", url=mcp_url(dict(cfg, capabilities=resources)),
        ))
        client = create_client(dict(cfg, framework=f"{cfg['framework']}:{name}"), trace)
        participants.append(client.as_agent(
            name=name, description=description,
            instructions="\n\n".join(filter(None, (cfg.get("system_prompt"), description, extra))),
            tools=[tool],
        ))
    return participants


def main(cfg, trace):
    client = create_client(cfg, trace)
    cap = cfg.get("capabilities") or {}
    instructions = cfg.get("system_prompt") or "You are a helpful assistant."
    tools = []
    mcp_tool = None
    if cap.get("native_mount"):
        from agent_framework import MCPStreamableHTTPTool

        mcp_tool = MCPStreamableHTTPTool(
            name="arena", url=mcp_url(cfg),
        )
        tools.append(mcp_tool)
        if cap.get("skills"):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from capabilities import skills_prompt

            sp = skills_prompt(cap["skills"])
            if sp:
                instructions = instructions + "\n\n" + sp
    agent = client.as_agent(
        name="BenchAgent",
        instructions=instructions,
        tools=tools,
    )

    async def go():
        if mcp_tool is not None:
            await mcp_tool.connect()
        try:
            return await agent.run(cfg["task"])
        finally:
            if mcp_tool is not None:
                try:
                    await mcp_tool.close()
                except Exception:  # noqa: BLE001
                    pass

    result = asyncio.run(go())
    final_message = next((m for m in reversed(result.messages) if m.role == "assistant" and m.text), None)
    answer = final_message.text if final_message is not None else ""
    tokens = None
    usage = getattr(result, "usage_details", None)
    if isinstance(usage, dict):
        tokens = usage.get("total_token_count") or usage.get("total_tokens")
    return answer, tokens, None


if __name__ == "__main__":
    run_and_emit(main)
