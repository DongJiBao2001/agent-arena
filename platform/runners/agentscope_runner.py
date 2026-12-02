# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""AgentScope 2.x runner: single Agent, no tools (fair comparison)."""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, mcp_url  # noqa: E402
from trace_timing import timing, tool_parent  # noqa: E402


def _skill_tracer(trace, framework):
    from agentscope.message import ToolResultState
    from agentscope.middleware import MiddlewareBase
    from agentscope.tool import ToolResponse

    class SkillTracer(MiddlewareBase):
        async def on_acting(self, agent, input_kwargs, next_handler):
            call = input_kwargs["tool_call"]
            started = time.perf_counter() if call.name == "Skill" else None
            async for item in next_handler(**input_kwargs):
                if started is not None and isinstance(item, ToolResponse):
                    ended = time.perf_counter()
                    text = "\n".join(block.text for block in item.content if block.type == "text")
                    trace.append({"kind": "tool", "framework": framework, "tool": call.name, "call_id": call.id,
                                  "parent_seq": tool_parent(trace, framework, call.name, call.id), "native": True,
                                  "arguments": str(call.input)[:200], "result": text[:400],
                                  "tool_ok": item.state == ToolResultState.SUCCESS,
                                  "timing_basis": "local-tool", **timing(started, ended, "sdk")})
                yield item

    return SkillTracer()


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
        cfg["_runtime_evidence"]["native_skill_files"] = bool(skill_dirs)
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
        if skill_dirs and (cfg.get("middlewares") or {}).get("tracing", True):
            agent_kwargs["middlewares"] = [_skill_tracer(trace, cfg.get("framework") or "agentscope")]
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
