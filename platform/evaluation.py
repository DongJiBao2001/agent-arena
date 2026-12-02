# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

import re

from parallel_audit import CASE_ID as AUDIT_CASE, TASK as AUDIT_TASK, audit_checks, parse_json
from task_suite import CASES_BY_TASK, field_checks

REIMBURSEMENT_TASK = (
    "出差住宿一线城市3晚，每晚480元，能否全额报销？"
    "用计算器算总额并查知识库报销标准。"
)
REIMBURSEMENT_CASE = "reimbursement-v1"
NO_ANSWER = {"", "(no final response)", "(no response)", "(non-json or streamed response)"}


def run_ok(result):
    return not result.get("error") and str(result.get("answer") or "").strip().lower() not in NO_ANSWER


def _has_number(text, value):
    text = str(text or "").replace(",", "")
    return bool(re.search(rf"(?<![\d.]){value}(?:\.0+)?(?!\d|\.\d)", text))


def _tool_results(trace, name):
    for entry in trace:
        tool = str(entry.get("tool") or "")
        if entry.get("kind") == "tool" and (tool == name or tool.endswith("_" + name)):
            text = str(entry.get("result") or "")
            if entry.get("tool_ok") is not False and not text.lstrip().lower().startswith("error:"):
                yield text


def _evaluate_suite(case, result, resource_mode):
    try:
        answer = parse_json(result.get("answer") or "")
    except (TypeError, ValueError):
        answer = {}
    checks = field_checks(answer, case["expected"])
    trace = result.get("trace") or []
    resources = None
    if any(entry.get("kind") != "tool" for entry in trace):
        if case["id"] == "leave-policy-v1":
            evidence = _tool_results(trace, "search_knowledge")
            if resource_mode == "egress":
                evidence = (text for entry in trace
                            for text in entry.get("system_all") or [str(entry.get("system") or "")]
                            if "# 参考知识（来自共享知识库" in text)
            resources = any("年假制度" in text and "满三年" in text
                            and _has_number(text, 10) for text in evidence)
        elif case["id"] == "unit-tool-chain-v1":
            conversions = list(_tool_results(trace, "unit_convert"))
            resources = (all(any(_has_number(text, value) for text in conversions) for value in (3750, 190))
                         and any(_has_number(text, 255) or _has_number(text, 65)
                                 for text in _tool_results(trace, "calculator")))
    return {"case": case["id"], "checks": checks,
            "answer_correct": run_ok(result) and all(checks.values()), "resources_verified": resources}


def evaluate(task, result, resource_mode):
    if task.strip() == AUDIT_TASK:
        checks = audit_checks(result.get("answer") or "")
        return {"case": AUDIT_CASE, "checks": checks,
                "answer_correct": run_ok(result) and all(checks.values()), "resources_verified": None}
    if task.strip() != REIMBURSEMENT_TASK:
        case = CASES_BY_TASK.get(task.strip())
        if case:
            return _evaluate_suite(case, result, resource_mode)
        return None
    answer = str(result.get("answer") or "")
    trace = result.get("trace") or []
    tools = [entry for entry in trace if entry.get("kind") == "tool"]

    def observed(name, expected):
        return any(
            (str(entry.get("tool") or "") == name or str(entry.get("tool") or "").endswith("_" + name))
            and entry.get("tool_ok") is not False
            and _has_number(entry.get("result"), expected)
            and not str(entry["result"]).lstrip().lower().startswith("error:")
            for entry in tools
        )

    text = re.sub(r"[*_\x60\s]", "", answer).lower()
    denies_reimbursement = re.search(
        r"(?:不可以|不能|不可|无法|不予|不支持)全额报销"
        r"|(?:no|noteligiblefor|ineligiblefor|doesnotqualifyfor)fullreimbursement",
        text,
    )
    suggests_reimbursement = "全额报销" in text or "fullreimbursement" in text
    static_evidence = any(
        "# 参考知识（来自共享知识库" in block and _has_number(block, 500)
        for entry in trace
        for block in (entry.get("system_all") or [str(entry.get("system") or "")])
    )
    checks = {
        "amount": _has_number(answer, 1440),
        "policy_limit": _has_number(answer, 500),
        "conclusion": suggests_reimbursement and not denies_reimbursement,
        "calculator_observed": observed("calculator", 1440),
        "knowledge_observed": static_evidence if resource_mode == "egress" else observed("search_knowledge", 500),
    }
    observed_trace = any(entry.get("kind") != "tool" for entry in trace)
    return {
        "case": REIMBURSEMENT_CASE,
        "checks": checks,
        "answer_correct": run_ok(result) and all(checks[key] for key in ("amount", "policy_limit", "conclusion")),
        "resources_verified": (checks["calculator_observed"] and checks["knowledge_observed"]
                               if observed_trace else None),
    }
