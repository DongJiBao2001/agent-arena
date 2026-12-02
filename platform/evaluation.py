# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

import json
import math
import re

from parallel_audit import CASE_ID as AUDIT_CASE, TASK as AUDIT_TASK, audit_checks, parse_json
from task_suite import CASES_BY_TASK, field_checks
from trace_timing import argument_key, executed_tools, is_model_step, result_key

GRADE_VERSION = "arena-grade-v3"
REIMBURSEMENT_TASK = (
    "出差住宿一线城市3晚，每晚480元，能否全额报销？"
    "用计算器算总额并查知识库报销标准。"
)
REIMBURSEMENT_CASE = "reimbursement-v1"
REIMBURSEMENT_EXPECTED = {"total_yuan": 1440, "nightly_limit_yuan": 500, "fully_reimbursable": True}
NO_ANSWER = {"", "(no final response)", "(no response)", "(non-json or streamed response)"}
NUMBER = r"(?<![\d.])(\d+(?:\.\d+)?|\.\d+)(?![\d.])"
POLICY_VERSIONS = {
    "报销制度": "55ca35af63af0fdd5486e5b6a6fdeb53b7c9765baee5f393aba5f29bf1dc7c93",
    "年假制度": "db4b8a0ea956aaff38450af52bc6b8325f43a0b6855efde1b8c2ce07ffa84c8d",
}


def run_ok(result):
    return not result.get("error") and str(result.get("answer") or "").strip().lower() not in NO_ANSWER


def _name_matches(entry, name):
    tool = str(entry.get("tool") or "")
    return tool == name or tool.endswith(("_" + name, "/" + name))


def tool_evidence(trace, name):
    return [entry for entry in executed_tools(trace, verified=True)
            if _name_matches(entry, name) and entry.get("tool_ok") is True]


def document_evidence(trace, resource_mode):
    entries = ([entry for entry in trace
                if entry.get("kind") == "context" and entry.get("name") == "knowledge_prefetch"
                and entry.get("context_found") is True and entry.get("timing_source") == "prefetch"]
               if resource_mode == "egress" else tool_evidence(trace, "search_knowledge"))
    return [source for entry in entries for source in entry.get("knowledge_sources", [])
            if source.get("kb_id") and source.get("document_version")]


def resource_check(matched, trace):
    if matched:
        return True
    if not any(is_model_step(entry) for entry in trace):
        return None
    if any(entry.get("kind") == "tool" and entry.get("timing_source") not in {"protocol", "skipped"}
           and not entry.get("execution_id") for entry in trace):
        return None
    return False


def grade_result(case, result, checks, resource_checks=None):
    resource_checks = resource_checks or {}
    resources = None
    if resource_checks and all(value is not None for value in resource_checks.values()):
        resources = all(resource_checks.values())
    elif False in resource_checks.values():
        resources = False
    return {
        "case": case, "version": GRADE_VERSION, "checks": checks | resource_checks,
        "answer_correct": run_ok(result) and all(checks.values()) if checks else None,
        "resources_verified": resources,
        "resource_status": ("not_applicable" if not resource_checks else "unverified" if resources is None
                            else "verified" if resources else "failed"),
        "passed": run_ok(result) and all(checks.values()) and (not resource_checks or resources is True),
    }


def _answer_json(result):
    try:
        return parse_json(str(result.get("answer") or ""))
    except (TypeError, ValueError):
        return None


def _numeric_result(entry, expected):
    try:
        value = float(entry.get("result"))
    except (TypeError, ValueError):
        return False
    return math.isclose(value, expected, rel_tol=0, abs_tol=1e-7)


def _conversion(trace, value, expected):
    for entry in tool_evidence(trace, "unit_convert"):
        args = entry.get("verified_arguments") or {}
        if args != {"value": value, "from_unit": "km", "to_unit": "m"}:
            continue
        output = re.fullmatch(r"\s*[\d.]+ km = ([\d.]+) m\s*", str(entry.get("result") or ""))
        if output and float(output.group(1)) == expected:
            yield entry


def _staged_chain_calculation(calculator, ready_at, expected):
    """Accept an available-length calculation backed by earlier intermediate results."""
    stock, segment = expected["stock_m"], expected["segment_b_m"]
    reserve, available = expected["reserve_m"], expected["available_m"]
    order_a, order_b = 16 * 145, 5 * segment
    used = order_a + order_b
    # For each output, alternatives list literal task inputs and earlier calculated inputs.
    recipes = {
        reserve: [((stock, .06), ()), ((stock, 6, 100), ())],
        order_a: [((16, 145), ())],
        order_b: [((5, segment), ())],
        used: [((16, 145, 5, segment), ()), ((5, segment), (order_a,)),
               ((16, 145), (order_b,)), ((), (order_a, order_b))],
        available: [((stock,), (reserve, used)), ((stock, 16, 145, 5, segment), (reserve,)),
                    ((stock,), (reserve, order_a, order_b)), ((stock, .06), (used,)),
                    ((stock, 6, 100), (used,)), ((stock, 16, 145), (reserve, order_b)),
                    ((stock, 5, segment), (reserve, order_a))],
    }
    calls = [entry for entry in calculator if entry.get("start_s") is not None
             and entry.get("end_s") is not None and entry["start_s"] >= ready_at]
    finished = {}
    for entry in sorted(calls, key=lambda call: call["end_s"]):
        expression = (entry.get("verified_arguments") or {}).get("expression")
        for output, alternatives in recipes.items():
            if output in finished or not _numeric_result(entry, output):
                continue
            if any(_uses_numbers(expression, *inputs, *derived)
                   and all(finished.get(value, math.inf) <= entry["start_s"] for value in derived)
                   for inputs, derived in alternatives):
                finished[output] = entry["end_s"]
    return available in finished


def _chain_evidence(trace, inputs, expected):
    first = list(_conversion(trace, inputs[0], expected["stock_m"]))
    second = list(_conversion(trace, inputs[1], expected["segment_b_m"]))
    calculator = tool_evidence(trace, "calculator")
    ordered = any(
        a["execution_id"] != b["execution_id"] and a.get("end_s") is not None and b.get("end_s") is not None
        and calc.get("start_s") is not None and max(a["end_s"], b["end_s"]) <= calc["start_s"]
        and _uses_numbers((calc.get("verified_arguments") or {}).get("expression"),
                          expected["stock_m"], expected["segment_b_m"])
        and any(_numeric_result(calc, expected[key]) for key in ("available_m", "shortage_m"))
        for a in first for b in second for calc in calculator
    )
    if not ordered:
        completed = [min((entry["end_s"] for entry in conversions if entry.get("end_s") is not None),
                         default=math.inf) for conversions in (first, second)]
        ordered = _staged_chain_calculation(calculator, max(completed), expected)
    evidence = {"stock_conversion": bool(first), "segment_conversion": bool(second),
                "calculator_after_conversions": ordered}
    return {key: resource_check(value, trace) for key, value in evidence.items()}


def _uses_numbers(expression, *values):
    expression = str(expression or "")
    literals = {float(value) for value in re.findall(NUMBER, expression)}
    return set(values) <= literals and bool(re.search(r"[+*/%-]", expression))


def _policy_check(trace, resource_mode, title):
    return resource_check(any(source["kb_id"] == "company-facts" and source.get("doc") == title
                              and source.get("document_version") == POLICY_VERSIONS[title]
                              for source in document_evidence(trace, resource_mode)), trace)


def _evaluate_suite(case, result, resource_mode):
    checks = field_checks(_answer_json(result), case["expected"])
    trace = result.get("trace") or []
    resources = {}
    if title := case.get("policy_document"):
        resources["policy_document"] = _policy_check(trace, resource_mode, title)
    if inputs := case.get("chain_inputs"):
        resources.update(_chain_evidence(trace, inputs, case["expected"]))
    if planning := case.get("planning_evidence"):
        steps = tool_evidence(trace, "calculator")
        initial = [entry for entry in steps if _uses_numbers(
            (entry.get("verified_arguments") or {}).get("expression"), *planning["initial_inputs"]
        ) and _numeric_result(entry, planning["initial_result"])]
        revised = [entry for entry in steps if _uses_numbers(
            (entry.get("verified_arguments") or {}).get("expression"), *planning["revised_inputs"]
        ) and _numeric_result(entry, planning["revised_result"])]
        capacity, demand = planning["revised_inputs"]
        update = json.dumps({"main_locked": True, "backup_capacity": capacity, "late_demand": demand,
                             "required_vehicle": "backup"}, sort_keys=True)
        updates = [entry for entry in tool_evidence(trace, "dispatch_update")
                   if entry.get("arguments_digest") == argument_key(
                       {"ticket": planning["ticket"], "initial_free": planning["initial_result"]})
                   and entry.get("result_digest") == result_key(update)]
        resources["replan_dependency"] = resource_check(any(
            all(value is not None for value in (a.get("end_s"), change.get("start_s"), change.get("end_s"), b.get("start_s")))
            and a["end_s"] <= change["start_s"] <= change["end_s"] <= b["start_s"]
            for a in initial for change in updates for b in revised if a["execution_id"] != b["execution_id"]
        ), trace)
    return grade_result(case["id"], result, checks, resources)


def _reimbursement_checks(result):
    parsed = _answer_json(result)
    if isinstance(parsed, dict):
        return field_checks(parsed, REIMBURSEMENT_EXPECTED)
    text = re.sub(r"[_\x60\s]", "", str(result.get("answer") or "")).replace("**", "").replace(",", "")
    amounts = re.findall(r"(?:住宿总额|住宿总费用|住宿费用总计|总金额|总额|合计|总计|共计|全额报销金额)"
                         r"(?:为|是|[:：=])*" + NUMBER + r"元", text)
    amounts += re.findall(r"(?:可|可以|能)全额报销" + NUMBER + r"元", text)
    limits = re.findall(r"(?:每晚(?:的)?(?:报销)?(?:上限|限额|标准|不超过))(?:为|是|[:：=])*"
                        + NUMBER + r"元", text)
    limits += re.findall(r"每晚" + NUMBER + r"元(?:的)?(?:上限|限额|标准)", text)
    # A plain expression is acceptable if it includes the requested arithmetic.
    amounts += re.findall(r"(?:480[×x*]3|3[×x*]480)[=＝]" + NUMBER + r"元", text)
    positive = re.search(r"(?:可以|可|能够|能|符合[^。；]{0,12}可)全额报销", text)
    negative = re.search(r"(?:不|不能|不可|无法|不得|不予|不支持|不可以)全额报销", text)
    return {"total_yuan": bool(amounts) and {float(value) for value in amounts} == {1440},
            "nightly_limit_yuan": bool(limits) and {float(value) for value in limits} == {500},
            "fully_reimbursable": bool(positive) and not negative}


def evaluate(task, result, resource_mode):
    if task.strip() == AUDIT_TASK:
        return grade_result(AUDIT_CASE, result, audit_checks(result.get("answer") or ""))
    if task.strip() == REIMBURSEMENT_TASK:
        trace = result.get("trace") or []
        applied = any(_uses_numbers((entry.get("verified_arguments") or {}).get("expression"), 480, 3)
                      and _numeric_result(entry, 1440) for entry in tool_evidence(trace, "calculator"))
        return grade_result(REIMBURSEMENT_CASE, result, _reimbursement_checks(result),
                            {"calculator_execution": resource_check(applied, trace),
                             "policy_document": _policy_check(trace, resource_mode, "报销制度")})
    if case := CASES_BY_TASK.get(task.strip()):
        return _evaluate_suite(case, result, resource_mode)
