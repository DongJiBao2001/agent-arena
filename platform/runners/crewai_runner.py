# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""CrewAI runner: single agent + single task crew, no tools."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs, sync_client_kwargs, mcp_url  # noqa: E402


def main(cfg, trace):
    os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
    os.environ["OTEL_SDK_DISABLED"] = "true"

    from crewai import Agent, Crew, LLM, Process, Task

    llm = LLM(
        model="openai/" + cfg["model"],
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        timeout=180,
    )
    # Inject traced clients directly: client_params would leak the same
    # http_client into both sync and async builders (type mismatch).
    from openai import AsyncOpenAI, OpenAI
    llm._client = OpenAI(
        base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=180,
        **sync_client_kwargs(cfg, trace),
    )
    llm._async_client = AsyncOpenAI(
        base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=180,
        **client_kwargs(cfg, trace),
    )
    cap = cfg.get("capabilities") or {}
    backstory = cfg.get("system_prompt") or "You are a helpful assistant."
    native_tools = []
    if cap.get("native_mount"):
        # crewai 1.15.43's Agent(mcps=...) path wraps tools in MCPNativeTool,
        # whose _run checks get_running_loop() inside a try and then unwinds
        # the transport with that RuntimeError as exc_val — anyio rejects
        # the cross-task cancel-scope exit ("no running event loop").
        # Workaround: discover via crewai's OWN resolver, then re-wrap each
        # tool with crewai's MCPToolWrapper, whose connect/call/disconnect
        # all live in ONE async context manager inside a single task.
        from crewai.mcp import MCPServerHTTP
        from crewai.mcp.tool_resolver import MCPToolResolver
        from crewai.tools.mcp_tool_wrapper import MCPToolWrapper

        class _QuietLogger:
            def log(self, *a, **k):
                pass

        resolver = MCPToolResolver(agent=None, logger=_QuietLogger())
        discovered, _ = resolver._resolve_native(
            MCPServerHTTP(url=mcp_url(cfg), streamable=True))
        for t in discovered:
            native_tools.append(MCPToolWrapper(
                mcp_server_params={"url": mcp_url(cfg)},
                tool_name=t.original_tool_name,
                tool_schema={"description": t.description,
                             "args_schema": getattr(t, "args_schema", None)},
                server_name="arena",
            ))
        if cap.get("skills"):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from capabilities import skills_prompt

            sp = skills_prompt(cap["skills"])
            if sp:
                backstory = backstory + "\n\n" + sp
    agent = Agent(
        role="Assistant",
        goal="Answer the user's task accurately and concisely.",
        backstory=backstory,
        llm=llm,
        verbose=False,
        allow_delegation=False,
        tools=native_tools,
    )
    task = Task(
        description=cfg["task"],
        expected_output="A direct, complete answer to the task.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    result = crew.kickoff()
    answer = str(result)
    tokens = None
    um = getattr(result, "token_usage", None)
    if um is not None:
        tokens = getattr(um, "total_tokens", None)
    return answer, tokens, None


if __name__ == "__main__":
    run_and_emit(main)
