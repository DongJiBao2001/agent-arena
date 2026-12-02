# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""AgentScope 2.x runner: single Agent, no tools (fair comparison)."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, mcp_url  # noqa: E402


def main(cfg, trace):
    from agentscope.agent import Agent
    from agentscope.credential import OpenAICredential
    from agentscope.message import UserMsg
    from agentscope.model import OpenAIChatModel
    from agentscope.tool import Toolkit

    model = OpenAIChatModel(
        credential=OpenAICredential(
            api_key=cfg["api_key"],
            base_url=cfg["base_url"],
        ),
        model=cfg["model"],
        stream=False,
        client_kwargs=client_kwargs(cfg, trace),
    )
    cap = cfg.get("capabilities") or {}
    if cap.get("native_mount"):
        # Native mount: MCP tools + native skill directories go straight
        # into AgentScope's Toolkit, so its own tool loop and progressive
        # skill disclosure consume the platform resources.
        from agentscope.mcp import MCPClient, HttpMCPConfig

        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from capabilities import SKILLS_DIR

        mcp = MCPClient(
            name="arena",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url=mcp_url(cfg)),
        )
        skill_dirs = [
            str(SKILLS_DIR / s) for s in (cap.get("skills") or [])
            if (SKILLS_DIR / s).is_dir()
        ]
        toolkit = Toolkit(mcps=[mcp], skills_or_loaders=skill_dirs)
    else:
        toolkit = Toolkit(tools=[])
    agent_kwargs = {}
    if cap.get("native_mount"):
        # Headless benchmark: no human to confirm tool calls, so bypass the
        # permission prompt (native tools would otherwise park on ASKING).
        from agentscope.permission import PermissionContext, PermissionMode
        from agentscope.state import AgentState

        agent_kwargs["state"] = AgentState(
            permission_context=PermissionContext(mode=PermissionMode.BYPASS),
        )
    agent = Agent(
        name="BenchAgent",
        system_prompt=cfg.get("system_prompt") or "You are a helpful assistant.",
        model=model,
        toolkit=toolkit,
        **agent_kwargs,
    )

    async def go():
        return await agent.reply(UserMsg(name="user", content=cfg["task"]))

    msg = asyncio.run(go())
    parts = []
    for block in msg.content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", ""))
    answer = "\n".join(p for p in parts if p) or str(msg.content)
    tokens = None
    usage = getattr(msg, "usage", None)
    if usage is not None:
        tokens = getattr(usage, "total_tokens", None)
    return answer, tokens, None


if __name__ == "__main__":
    run_and_emit(main)
