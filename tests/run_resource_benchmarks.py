# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Run the public MCP, document retrieval and no-resource benchmarks on Arena."""
import argparse
import json
import os
import time

import httpx

PUBLIC_MCP = "https://learn.microsoft.com/api/mcp"
KB_NAME = "评测样例 · 蓝杉零售设备知识库"
POLICY = "设备借用制度"
EVENT = "白桦临时营业点设备登记"
DOCUMENTS = {
    POLICY: (
        "# 蓝杉零售设备借用制度\n\n"
        "移动扫码枪最长借用 4 个工作日，押金为每台 180 元。"
        "跨店借用移动扫码枪须通过审批代码 ST-R18 提交。"
    ),
    EVENT: (
        "# 白桦临时营业点设备登记\n\n"
        "蓝杉零售白桦临时营业点的开业活动需借用移动扫码枪 2 台，计划借用 3 个工作日。"
        "活动登记由门店运营负责。"
    ),
    "仓库固定资产盘点": (
        "# 仓库固定资产盘点\n\n北仓盘点对象为托盘和装卸设备。"
        "每月最后一个工作日完成固定资产盘点。"
    ),
}
SYSTEM_PROMPT = "你是严谨的业务助手。按任务要求使用指定资源，只输出要求的最终内容。"


def call(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    if response.is_error:
        raise RuntimeError(f"{method} {path}: HTTP {response.status_code}: {response.text[:200]}")
    return response.json()


def prepare_mcp(client, catalog):
    server = next((item for item in catalog["mcp_servers"] if item["url"] == PUBLIC_MCP), None)
    if server is None:
        server = call(client, "POST", "/api/mcp", json={"name": "Microsoft Learn 官方文档", "url": PUBLIC_MCP})
    indexed = {tool["remote_name"]: tool["name"] for tool in server["tools"]}
    tools = [indexed["microsoft_docs_fetch"], indexed["microsoft_docs_search"]]
    data = [
        {
            "id": "wsl-fetch",
            "task": (
                "使用 Microsoft Learn 外部工具读取英文官方文档 "
                "https://learn.microsoft.com/en-us/windows/wsl/basic-commands 。"
                "从文档取出列出所有已安装发行版及其详细信息的完整命令，以及关闭所有运行中的发行版的完整命令。"
                "只输出 JSON，键为 list_verbose 和 stop_all。两个值都使用完整英文命令。"
            ),
            "expected": {"json": {"list_verbose": "wsl --list --verbose", "stop_all": "wsl --shutdown"},
                         "tools": [tools[0]]},
        },
        {
            "id": "sandbox-search",
            "task": (
                "使用 Microsoft Learn 外部文档搜索工具查询 Windows Sandbox configuration file extension。"
                "只回答 Windows Sandbox 配置文件的扩展名，保留开头的点，使用小写，不要加引号、反引号或说明。"
            ),
            "expected": {"exact": ".wsb", "tools": [tools[1]]},
        },
    ]
    return "评测样例 · 公网 MCP 文档查询", "mcp.jsonl", data, {"native_mount": True, "tools": tools}


def prepare_knowledge(client, catalog):
    kb = next((item for item in catalog["knowledge_bases"] if item["name"] == KB_NAME), None)
    if kb is None:
        kb = call(client, "POST", "/api/kb", json={"name": KB_NAME})
        for title, text in DOCUMENTS.items():
            call(client, "POST", f"/api/kb/{kb['id']}/doc", json={"title": title, "text": text})
    preview = call(client, "GET", f"/api/kb/{kb['id']}/search",
                   params={"q": "白桦临时营业点移动扫码枪借用数量和押金"})
    titles = {hit["doc"] for hit in preview["hits"]}
    if not {POLICY, EVENT} <= titles:
        raise RuntimeError(f"检索预览未命中必要文档：{titles}")
    print(f"检索预览 {preview['backend']['backend']}，返回 {', '.join(hit['doc'] for hit in preview['hits'])}",
          flush=True)
    data = [
        {
            "id": "scanner-policy",
            "task": "查阅知识库中的蓝杉零售设备借用制度。移动扫码枪最长借用多少个工作日、每台押金多少元，跨店借用的审批代码是什么？"
                    "只输出 JSON，键为 max_workdays、deposit_per_unit_yuan、approval_code。",
            "expected": {"json": {"max_workdays": 4, "deposit_per_unit_yuan": 180, "approval_code": "ST-R18"},
                         "knowledge_sources": [f"{KB_NAME} / {POLICY}"]},
        },
        {
            "id": "branch-deposit",
            "task": "查知识库里白桦临时营业点开业活动需要借用的移动扫码枪数量，以及设备借用制度中的每台押金。"
                    "使用计算器计算押金总额。只输出 JSON，键为 units 和 total_deposit_yuan。",
            "expected": {"json": {"units": 2, "total_deposit_yuan": 360}, "tools": ["calculator"],
                         "knowledge_sources": [f"{KB_NAME} / {POLICY}", f"{KB_NAME} / {EVENT}"]},
        },
    ]
    capabilities = {"native_mount": True, "knowledge": [kb["id"]], "tools": ["calculator"]}
    return "评测样例 · 知识库检索与跨文档计算", "knowledge.json", data, capabilities


def prepare_control(_client, _catalog):
    data = [
        {
            "id": "strict-extraction",
            "task": "从采购记录抽取字段。采购单 DS-415，数量 12，供应商未确认，发票号未填写。"
                    "只输出 JSON，键为 order、quantity、confirmed、invoice，"
                    "其中 confirmed 使用布尔值，未填写的 invoice 使用 null。",
            "expected": {"json": {"order": "DS-415", "quantity": 12, "confirmed": False, "invoice": None}},
        },
        {
            "id": "invoice-arithmetic",
            "task": "8 件配件单价 79 元，另有 2 件包材单价 34 元。按两项合计后抵扣 7 元运费补贴。"
                    "只输出 JSON，键为 subtotal_yuan、payable_yuan，数值用整数。",
            "expected": {"json": {"subtotal_yuan": 700, "payable_yuan": 693}},
        },
    ]
    return "评测样例 · 结构化抽取与无工具计算", "control.json", data, {}


SUITES = {"mcp": prepare_mcp, "knowledge": prepare_knowledge, "control": prepare_control}


def run_suite(client, key, config, model_config_id, frameworks):
    name, filename, cases, capabilities = config
    if filename.endswith(".jsonl"):
        content = "\n".join(json.dumps(case, ensure_ascii=False) for case in cases)
    else:
        content = json.dumps({"cases": cases} if key == "knowledge" else cases, ensure_ascii=False)
    dataset = call(client, "POST", "/api/datasets", json={
        "name": name, "filename": filename, "content": content,
    })
    batch = call(client, "POST", f"/api/datasets/{dataset['id']}/runs", json={
        "model_config_id": model_config_id, "frameworks": frameworks, "system_prompt": SYSTEM_PROMPT,
        "capabilities": capabilities,
    })
    batch_id = batch["id"]
    print(f"{key} dataset={dataset['id']} batch={batch_id} frameworks={len(frameworks)}", flush=True)
    last_completed = 0
    while batch["status"] == "running":
        time.sleep(2)
        batch = call(client, "GET", f"/api/dataset-runs/{batch_id}")
        if batch["completed"] > last_completed:
            last_completed = batch["completed"]
            case = batch["cases"][-1]
            failures = []
            for result in case["results"]:
                grade = result["evaluation"]
                if not grade["passed"]:
                    failed = [check for check, passed in grade["checks"].items() if not passed]
                    failures.append((result["framework"], failed or ["execution"]))
            print(f"{key} {case['id']} run={case['run_id']} "
                  f"pass={len(case['results']) - len(failures)}/{len(case['results'])} failed={failures}", flush=True)
    if batch["status"] != "completed":
        raise RuntimeError(f"批次 {batch_id} 状态为 {batch['status']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--only", choices=SUITES)
    parser.add_argument("--framework", action="append")
    parser.add_argument("--model-base-url", required=True)
    parser.add_argument("--model-id", required=True)
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=30, trust_env=False) as client:
        catalog = call(client, "GET", "/api/capabilities")
        frameworks = args.framework or [item["id"] for item in call(client, "GET", "/api/frameworks")]
        model = call(client, "POST", "/api/models", json={
            "name": "资源评测", "base_url": args.model_base_url, "model": args.model_id,
            "api_key": os.getenv("ARENA_BENCHMARK_MODEL_KEY", ""),
        })
        for key in ([args.only] if args.only else SUITES):
            run_suite(client, key, SUITES[key](client, catalog), model["id"], frameworks)


if __name__ == "__main__":
    main()
