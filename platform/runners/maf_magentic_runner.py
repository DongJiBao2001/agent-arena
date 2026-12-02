# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Run MAF Magentic with calculator and policy specialists."""

import asyncio
from contextlib import AsyncExitStack

from _common import run_and_emit
from maf_runner import create_client, create_reimbursement_specialists


def main(cfg, trace):
    from agent_framework.orchestrations import MagenticBuilder

    async def go():
        async with AsyncExitStack() as stack:
            participants = await create_reimbursement_specialists(cfg, trace, stack)
            manager = create_client(dict(cfg, framework=f"{cfg['framework']}:manager"), trace).as_agent(
                name="ReimbursementManager",
                instructions=(cfg.get("system_prompt") or "") +
                "\nCoordinate the specialists efficiently. Obtain the calculator result and knowledge-base "
                "evidence through the specialists before answering. Respond to the user in Chinese.",
            )
            workflow = MagenticBuilder(participants=participants, manager_agent=manager,
                                       max_round_count=8, max_reset_count=2).build()
            return await workflow.run(cfg["task"])

    run = asyncio.run(go())
    steps = []
    for event in run:
        if event.type != "magentic_orchestrator":
            continue
        kind = event.data.event_type.value
        step = {"type": kind}
        if kind == "progress_ledger_updated":
            ledger = event.data.content
            step.update(satisfied=ledger.is_request_satisfied.answer, next_speaker=ledger.next_speaker.answer)
        steps.append(step)
    outputs = run.get_outputs()
    return (outputs[-1].text if outputs else ""), None, steps


if __name__ == "__main__":
    run_and_emit(main)
