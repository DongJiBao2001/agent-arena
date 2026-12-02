# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Run a fixed MAF graph with two concurrent specialists and one synthesis."""

import asyncio
import time
from contextlib import AsyncExitStack
from typing import Never

from _common import run_and_emit
from maf_runner import create_client, create_reimbursement_specialists


def main(cfg, trace):
    from agent_framework import WorkflowBuilder, WorkflowContext, executor

    steps = []
    started = cfg.get("trace_origin", time.perf_counter())

    def mark(name, began):
        steps.append({"node": name, "start_s": round(began - started, 4),
                      "end_s": round(time.perf_counter() - started, 4)})

    @executor(id="dispatch")
    async def dispatch(task: str, ctx: WorkflowContext[str]) -> None:
        await ctx.send_message(task)

    def specialist(agent):
        @executor(id=agent.name.lower())
        async def execute(task: str, ctx: WorkflowContext[str]) -> None:
            began = time.perf_counter()
            response = await agent.run(task)
            mark(agent.name, began)
            await ctx.send_message(f"{agent.name}: {response.text}")

        return execute

    async def go():
        async with AsyncExitStack() as stack:
            agents = await create_reimbursement_specialists(cfg, trace, stack)
            branches = [specialist(agent) for agent in agents]
            synthesizer = create_client(dict(cfg, framework=f"{cfg['framework']}:synthesis"), trace).as_agent(
                name="ReimbursementSynthesis",
                instructions=(cfg.get("system_prompt") or "") +
                "\nUse the supplied calculation and policy evidence to answer the original question in Chinese.",
            )

            @executor(id="synthesis")
            async def synthesis(results: list[str], ctx: WorkflowContext[Never, str]) -> None:
                began = time.perf_counter()
                evidence = "\n\n".join(results)
                response = await synthesizer.run(f"{cfg['task']}\n\n{evidence}")
                mark("synthesis", began)
                await ctx.yield_output(response.text)

            workflow = (WorkflowBuilder(start_executor=dispatch)
                        .add_fan_out_edges(dispatch, branches)
                        .add_fan_in_edges(branches, synthesis)
                        .build())
            run = await workflow.run(cfg["task"])
            return run.get_outputs()

    outputs = asyncio.run(go())
    return (outputs[-1] if outputs else ""), None, steps


if __name__ == "__main__":
    run_and_emit(main)
