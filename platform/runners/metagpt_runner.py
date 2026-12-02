# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""MetaGPT runner: single Role + single Action with an in-memory config."""
import asyncio
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, client_kwargs  # noqa: E402


def main(cfg, trace):
    # MetaGPT has no native MCP/tool-loop entry point (1.0.0). When the
    # task asks for native_mount, fall back to egress injection: strip the
    # flag so the shared central tool loop still serves tools/skills/kb.
    caps = dict(cfg.get("capabilities") or {})
    if caps.get("native_mount"):
        caps.pop("native_mount")
        cfg = dict(cfg, capabilities=caps)
    bundled_source = Path(__file__).resolve().parents[2] / ".metagpt-src"
    if (bundled_source / "metagpt").is_dir():
        sys.path.insert(0, str(bundled_source))

    # The SDK validates a default configuration during import. Give it a
    # disposable bootstrap config and pass the real gateway to Context.
    from metagpt import const

    with TemporaryDirectory(prefix="arena-metagpt-") as temp:
        const.CONFIG_ROOT = Path(temp)
        (const.CONFIG_ROOT / "config2.yaml").write_text(
            "llm:\n  api_type: openai\n  api_key: arena-bootstrap\n", encoding="utf-8"
        )
        return _run(cfg, trace)


def _run(cfg, trace):
    from metagpt.actions import Action
    from metagpt.config2 import Config
    from metagpt.context import Context
    from metagpt.roles import Role
    from metagpt.schema import Message
    from openai import AsyncOpenAI

    class AnswerAction(Action):
        async def run(self, history):
            if isinstance(history, list):
                task = history[-1].content if history else cfg["task"]
            else:
                task = str(history)
            system = cfg.get("system_prompt") or "You are a helpful assistant."
            async with AsyncOpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"],
                                   timeout=180, **client_kwargs(cfg, trace)) as client:
                self.llm.aclient = client
                return await self.llm.aask(task, system_msgs=[system])

    async def go():
        ctx = Context(config=Config.from_llm_config({
            "api_type": "openai",
            "model": cfg["model"],
            "base_url": cfg["base_url"],
            "api_key": cfg["api_key"],
        }))
        role = Role(name="Bench", context=ctx)
        role.set_actions([AnswerAction(context=ctx)])
        msg = Message(content=cfg["task"], role="user")
        reply = await role.run(msg)
        return reply.content if reply else ""

    answer = asyncio.run(go())
    answer = str(answer or "")
    # Role react may swallow the action output; fall back to the last
    # non-empty LLM response captured by the trace.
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
