"""Run the Arena reimbursement case against a saved local Nexent outlet."""

import argparse
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
import socket
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "platform"))
from model_relay import model_relay
from nexent_gateway import load_outlet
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


async def benchmark(outlet, model_id, frameworks):
    preset = list_evaluations()[0]
    request = CompareRequest(
        task=preset["task"], model=outlet["model"], frameworks=frameworks,
        system_prompt=preset["system_prompt"], capabilities=preset["capabilities"],
    )
    async with resource_server() as mcp_url:
        os.environ["ARENA_MCP_URL"] = mcp_url
        with model_relay(outlet) as gateway:
            print(f"正在运行 {len(request.frameworks)} 个执行项，模型 {request.model}", flush=True)
            return await run_compare(request, gateway=gateway, model_source={
                "system": "nexent", "model_id": model_id, "revision": outlet["revision"],
            })


async def benchmark_audit(outlet, model_id):
    with model_relay(outlet) as gateway:
        source = {"system": "nexent", "model_id": model_id, "revision": outlet["revision"]}
        for round_no, frameworks in enumerate((AUDIT_FRAMEWORKS, AUDIT_FRAMEWORKS[::-1]), start=1):
            print(f"真实模型 {outlet['model']}，批量审计第 {round_no}/2 批", flush=True)
            request = CompareRequest(
                task=AUDIT_TASK, system_prompt=AUDIT_PROMPT,
                model=outlet["model"], frameworks=list(frameworks),
            )
            print_record(await run_compare(request, gateway=gateway, model_source=source, sequential=True))


async def benchmark_suite(outlet, model_id, case_keys, frameworks=None):
    frameworks = list(FRAMEWORKS) if frameworks is None else frameworks
    async with resource_server() as mcp_url:
        os.environ["ARENA_MCP_URL"] = mcp_url
        with model_relay(outlet) as gateway:
            source = {"system": "nexent", "model_id": model_id, "revision": outlet["revision"]}
            for key in case_keys:
                case = CASES[key]
                print(f"正在运行 {case['label']}，{len(frameworks)} 项，模型 {outlet['model']}", flush=True)
                request = CompareRequest(
                    task=case["task"], model=outlet["model"], frameworks=frameworks,
                    system_prompt=case["system_prompt"], capabilities=case["capabilities"],
                )
                print_record(await run_compare(request, gateway=gateway, model_source=source))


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
    parser.add_argument("--model-id", required=True, type=int)
    parser.add_argument("--container", default="nexent-runtime")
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
    outlet = load_outlet(args.container, args.model_id)
    if args.compare_suite or args.suite_case:
        asyncio.run(benchmark_suite(outlet, args.model_id, [args.suite_case] if args.suite_case else CASES))
        return
    if args.compare_maf_audit:
        asyncio.run(benchmark_audit(outlet, args.model_id))
        return
    frameworks = list(FRAMEWORKS)
    if args.compare_maf_magentic:
        frameworks = ["maf", "maf_magentic"]
    elif args.framework:
        frameworks = [args.framework]
    print_record(asyncio.run(benchmark(outlet, args.model_id, frameworks)))


if __name__ == "__main__":
    main()
