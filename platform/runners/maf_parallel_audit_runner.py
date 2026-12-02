# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Run the same audit packets in one Agent, in a serial graph, or in a parallel graph."""

import asyncio
import json
import time
from typing import Never

from _common import run_and_emit
from maf_runner import create_client
from parallel_audit import PACKETS, parse_json


def main(cfg, trace):
    from agent_framework import WorkflowBuilder, WorkflowContext, executor

    mode = cfg["framework"]
    steps = []
    started = cfg.get("trace_origin", time.perf_counter())

    async def audit(name, prompt):
        began = time.perf_counter()
        client = create_client(dict(cfg, framework=f"{mode}:{name}"), trace)
        agent = client.as_agent(name=name, instructions=cfg["system_prompt"])
        response = await agent.run(prompt)
        steps.append({"node": name, "start_s": round(began - started, 4),
                      "end_s": round(time.perf_counter() - started, 4)})
        return response.text

    @executor(id="dispatch")
    async def dispatch(state: dict, ctx: WorkflowContext[dict]) -> None:
        await ctx.send_message(state)

    def branch(name, packet):
        @executor(id=name)
        async def execute(state: dict, ctx: WorkflowContext[dict]) -> None:
            answer = await audit(name, packet + f"\n返回 JSON，最外层只包含键 {name}，值为该项结果。")
            parsed = parse_json(answer)
            await ctx.send_message({**state, name: parsed[name]})

        return execute

    def add_output(results):
        return json.dumps({key: value for result in results for key, value in result.items()}, ensure_ascii=False)

    @executor(id="parallel_output")
    async def parallel_output(results: list[dict], ctx: WorkflowContext[Never, str]) -> None:
        await ctx.yield_output(add_output(results))

    @executor(id="serial_output")
    async def serial_output(result: dict, ctx: WorkflowContext[Never, str]) -> None:
        await ctx.yield_output(add_output([result]))

    async def go():
        if mode == "maf_audit_single":
            return await audit("all_sections", cfg["task"])
        branches = [branch(name, packet) for name, packet in PACKETS.items()]
        workflow = WorkflowBuilder(start_executor=dispatch)
        if mode == "maf_audit_parallel":
            workflow.add_fan_out_edges(dispatch, branches).add_fan_in_edges(branches, parallel_output)
        else:
            workflow.add_chain([dispatch, *branches, serial_output])
        result = await workflow.build().run({})
        outputs = result.get_outputs()
        return outputs[-1] if outputs else ""

    return asyncio.run(go()), None, steps


if __name__ == "__main__":
    run_and_emit(main)
