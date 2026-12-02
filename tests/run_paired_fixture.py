# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Exercise real framework subprocesses and MCP through a local deterministic model."""
import argparse
import asyncio
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_benchmark import benchmark_paired, resource_server
import server
from task_suite import CASES, PAIRED_CASES


def tool_name(tools, name):
    return next((key for key in tools if key == name or key.endswith(("_" + name, "/" + name))), None)


def fixture_reply(payload):
    messages = payload["messages"]
    conversation = json.dumps(messages, ensure_ascii=False)
    case = next(case for key in PAIRED_CASES if (case := CASES[key])["task"] in conversation.replace("\\n", "\n")
                or case["task"] in "\n".join(str(message.get("content")) for message in messages))
    tools = [tool["function"]["name"] for tool in (payload.get("tools") or [])]
    calls = [call["function"] for message in messages for call in (message.get("tool_calls") or [])]
    evidence = [message for message in messages if message["role"] == "tool"
                or (message["role"] == "user" and "Observation:" in str(message.get("content")))]
    assert payload.get("temperature") == 0 and payload.get("top_p") == 1
    selected = None
    arguments = {}
    if case.get("policy_document") and not evidence:
        selected, arguments = "search_knowledge", {"query": "年假制度 入职 结转 年假"}
    if case.get("chain_inputs"):
        if len(evidence) < 2:
            offset = min(len(evidence), 1)
            selected = "unit_convert"
            arguments = {"value": case["chain_inputs"][offset], "from_unit": "km", "to_unit": "m"}
        elif len(evidence) == 2:
            expected = case["expected"]
            selected = "calculator"
            arguments = {"expression": f"{expected['stock_m']}-16*145-5*{expected['segment_b_m']}-{expected['reserve_m']}"}
    if planning := case.get("planning_evidence"):
        if len(evidence) == 1:
            selected, arguments = "dispatch_update", {"ticket": planning["ticket"],
                                                       "initial_free": planning["initial_result"]}
        elif len(evidence) in {0, 2}:
            a, b = planning["initial_inputs" if not evidence else "revised_inputs"]
            selected, arguments = "calculator", {"expression": f"{a}-{b}"}
    answer = json.dumps(case["expected"], ensure_ascii=False)
    if selected is None and "final_answer" in tools:
        selected, arguments = "final_answer", {"answer": answer}
    message = {"role": "assistant", "content": answer}
    finish = "stop"
    if selected:
        actual = tool_name(tools, selected)
        if not actual:
            raise ValueError(f"{case['id']}: {selected} is not exposed; available={tools}")
        message = {"role": "assistant", "content": None, "tool_calls": [{
            "id": f"call_fixture_{max(len(calls), len(evidence)) + 1}", "type": "function",
            "function": {"name": actual, "arguments": json.dumps(arguments)},
        }]}
        finish = "tool_calls"
    return {
        "id": "chatcmpl-arena-fixture", "object": "chat.completion", "created": int(time.time()),
        "model": payload["model"], "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 23, "completion_tokens": 7, "total_tokens": 30},
    }


@contextmanager
def local_gateway():
    token = "arena-fixture"

    class FixtureHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + token:
                    raise ValueError("unexpected fixture request")
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                response = fixture_reply(payload)
                status = 200
            except (AssertionError, KeyError, StopIteration, TypeError, ValueError) as exc:
                response, status = {"error": {"message": f"fixture: {type(exc).__name__} {exc}"}}, 400
            data = json.dumps(response, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}/v1", token
        finally:
            httpd.shutdown()
            thread.join()


async def validate(repetitions):
    async with resource_server() as mcp_url:
        saved = os.environ.get("ARENA_MCP_URL")
        os.environ["ARENA_MCP_URL"] = mcp_url
        try:
            with local_gateway() as gateway:
                blocks, deltas = await benchmark_paired("arena-fixture", gateway, repetitions=repetitions, warmup=0,
                                                       provider_mode="deterministic_fixture")
        finally:
            if saved is None:
                os.environ.pop("ARENA_MCP_URL", None)
            else:
                os.environ["ARENA_MCP_URL"] = saved
    failures = []
    count = 0
    for block in blocks:
        record = json.loads((server.RESULTS / f"{block['run_id']}.json").read_text(encoding="utf-8"))
        for result in record["results"]:
            count += 1
            trace = result.get("trace", [])
            models = [row for row in trace if row["kind"] == "model"]
            executions = [row for row in trace if row["kind"] == "tool" and row.get("execution_id")]
            metrics = result["trace_summary"]
            ok = (result["evaluation"]["passed"] and result["execution"]["track"] == "framework"
                  and metrics["gateway_attempts"] == len(models)
                  and metrics["llm_calls"] == len(models) and metrics["total_tokens"] == len(models) * 30
                  and metrics["tool_requests"] == sum(len(row.get("tool_calls") or []) for row in models)
                  and metrics["verified_tool_calls"] == len({row["execution_id"] for row in executions})
                  and result["end_to_end_s"] >= result["elapsed_s"] and metrics["first_token_s"] is None)
            if not ok:
                failures.append((block["id"], result["framework"], result.get("error"), result["evaluation"]))
    print(f"Validated {count - len(failures)}/{count} framework runs and {len(deltas)} paired groups", flush=True)
    for failure in failures:
        print(failure, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--repetitions", type=int, default=1)
    asyncio.run(validate(command.parse_args().repetitions))
