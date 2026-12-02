# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Run Arena benchmarks against a user-supplied Chat Completions endpoint."""

import argparse
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
import socket
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "platform"))
from model_profiles import normalize_url
from model_relay import model_relay
from server import FRAMEWORKS, RUNNER_VARIANTS, CompareRequest, list_evaluations, run_compare
from parallel_audit import SYSTEM_PROMPT as AUDIT_PROMPT, TASK as AUDIT_TASK
from task_suite import CASES

AUDIT_FRAMEWORKS = ("maf_audit_single", "maf_audit_serial", "maf_audit_parallel")


@asynccontextmanager
async def resource_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = await asyncio.create_subprocess_exec(
        str(ROOT / ".venv-crew" / "Scripts" / "python.exe"), "-B",
        str(ROOT / "platform" / "mcp_server.py"), "--port", str(port),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        for _ in range(80):
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.close()
                await writer.wait_closed()
                break
            except OSError:
                if proc.returncode is not None:
                    raise RuntimeError("Arena MCP 服务启动失败")
                await asyncio.sleep(0.15)
        else:
            raise RuntimeError("Arena MCP 服务启动超时")
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


async def benchmark(model, gateway, frameworks):
    preset = list_evaluations()[0]
    request = CompareRequest(
        task=preset["task"], model=model, frameworks=frameworks,
        system_prompt=preset["system_prompt"], capabilities=preset["capabilities"],
    )
    print(f"正在运行 {len(request.frameworks)} 个执行项，模型 {model}", flush=True)
    print_record(await run_compare(request, gateway=gateway, model_source={"system": "cli"}))


async def benchmark_audit(model, gateway):
    for round_no, frameworks in enumerate((AUDIT_FRAMEWORKS, AUDIT_FRAMEWORKS[::-1]), start=1):
        print(f"模型 {model}，批量审计第 {round_no}/2 批", flush=True)
        request = CompareRequest(
            task=AUDIT_TASK, system_prompt=AUDIT_PROMPT,
            model=model, frameworks=list(frameworks),
        )
        print_record(await run_compare(request, gateway=gateway, model_source={"system": "cli"}, sequential=True))


async def benchmark_suite(model, gateway, case_keys):
    frameworks = list(FRAMEWORKS)
    for key in case_keys:
        case = CASES[key]
        print(f"正在运行 {case['label']}，{len(frameworks)} 项，模型 {model}", flush=True)
        request = CompareRequest(
            task=case["task"], model=model, frameworks=frameworks,
            system_prompt=case["system_prompt"], capabilities=case["capabilities"],
        )
        print_record(await run_compare(request, gateway=gateway, model_source={"system": "cli"}))


async def run_benchmark(args, profile):
    with model_relay(profile) as gateway:
        if args.compare_maf_audit:
            await benchmark_audit(profile["model"], gateway)
            return
        async with resource_server() as mcp_url:
            os.environ["ARENA_MCP_URL"] = mcp_url
            if args.compare_suite or args.suite_case:
                case_keys = [args.suite_case] if args.suite_case else CASES
                await benchmark_suite(profile["model"], gateway, case_keys)
                return
            frameworks = list(FRAMEWORKS)
            if args.compare_maf_magentic:
                frameworks = ["maf", "maf_magentic"]
            elif args.framework:
                frameworks = [args.framework]
            await benchmark(profile["model"], gateway, frameworks)


def print_record(record):
    print(f"结果 {record['id']}，总耗时 {record['wall_s']} 秒", flush=True)
    for result in record["results"]:
        evaluation = result["evaluation"]
        print(result["framework"], "运行", result["ok"], "答案", evaluation["answer_correct"],
              "资源", evaluation["resources_verified"],
              "秒", result.get("elapsed_s"), "Token", result.get("tokens"), "检查", evaluation["checks"],
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-base-url", required=True, help="OpenAI-compatible API base URL")
    parser.add_argument("--model-id", required=True, help="Model identifier sent to the provider")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--compare-maf-magentic", action="store_true",
                           help="Compare MAF single-agent and its Magentic workflow on the same case")
    selection.add_argument("--compare-maf-audit", action="store_true",
                           help="Compare MAF single-agent, serial and parallel workflows on a batch audit")
    selection.add_argument("--compare-suite", action="store_true",
                           help="Run every registered framework on the four task types")
    selection.add_argument("--suite-case", choices=CASES, help="Run every framework on one suite case")
    selection.add_argument("--framework", choices=(FRAMEWORKS.keys() | RUNNER_VARIANTS.keys()) - set(AUDIT_FRAMEWORKS),
                           help="Run one Arena framework or workflow variant")
    args = parser.parse_args()
    try:
        base_url = normalize_url(args.model_base_url)
    except ValueError as exc:
        parser.error(str(exc))
    model = args.model_id.strip()
    if not model:
        parser.error("--model-id must not be blank")
    # The credential remains in this process. The runners use the relay's token.
    api_key = os.environ.pop("ARENA_BENCHMARK_MODEL_KEY", "").strip()
    asyncio.run(run_benchmark(args, {"base_url": base_url, "model": model, "api_key": api_key}))


if __name__ == "__main__":
    main()
