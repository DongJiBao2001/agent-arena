# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Deterministic cases for comparing Arena runners across task types."""

from parallel_audit import CASE_ID as AUDIT_CASE, SYSTEM_PROMPT as AUDIT_PROMPT, TASK as AUDIT_TASK


JSON_PROMPT = "请用中文完成任务，按要求只输出一个 JSON 对象，键名使用给定英文，禁止 Markdown 和额外说明。"

CASES = {
    "intake": {
        "id": "purchase-intake-v1",
        "label": "结构化信息抽取",
        "system_prompt": JSON_PROMPT,
        "task": """从以下采购交接信息提取当前有效数据。旧邮件和草案可能已被后续信息更正。
11月16日旧邮件：采购单 PO-7429 原拟采购 12 台主机，每台 4600 元，11月30日送达，申请人为罗颖。
11月18日审批：最终采购 9 台，每台 4350 元，原申请人及订单编号不变。
11月19日收货部补充：最终交货改到 2026年12月3日。仍未收到供应商确认，发票号也未提供。
输出键且仅输出这些键：order_id（字符串）、requester（字符串）、quantity（整数）、
unit_price_yuan（整数）、delivery_date（YYYY-MM-DD 字符串）、supplier_confirmed（布尔值）、
invoice_no（未知用 JSON null）。""",
        "capabilities": {},
        "expected": {"order_id": "PO-7429", "requester": "罗颖", "quantity": 9,
                     "unit_price_yuan": 4350, "delivery_date": "2026-12-03",
                     "supplier_confirmed": False, "invoice_no": None},
    },
    "leave": {
        "id": "leave-policy-v1",
        "label": "知识库规则推断",
        "system_prompt": JSON_PROMPT,
        "task": """依据共享知识库《年假制度》判断以下情形。员工于 2022-02-01 入职，今天是 2026-03-20，
有 2025 年结转的年假 4 天，2026 年本年额度尚未使用。他准备今天请 2.5 天年假，先扣结转额度。
请使用共享知识库中提供或检索到的制度。输出 annual_days（本年额度）、carry_expires（结转到期日，
YYYY-MM-DD）、carry_remaining（用掉 2.5 天后的结转余额）、current_remaining（之后的本年余额）、
source（制度标题）。""",
        "capabilities": {"native_mount": True, "knowledge": ["company-facts"]},
        "policy_document": "年假制度",
        "expected": {"annual_days": 10, "carry_expires": "2026-03-31", "carry_remaining": 1.5,
                     "current_remaining": 10, "source": "年假制度"},
    },
    "chain": {
        "id": "unit-tool-chain-v1",
        "label": "多工具链式计算",
        "system_prompt": JSON_PROMPT,
        "task": """仓库有一卷 3.75 km 的线缆。订单 A 要 16 段，每段 145 m。订单 B 要 5 段，每段 0.19 km。
留作安全余量的是原始总长度的 6%，先扣掉，不用于现有订单或新订单。现有订单分配后，新订单还需要 320 m。
先用 unit_convert 分别把两处 km 数值转换成 m，再用 calculator 计算余量和是否短缺。
输出 stock_m（原始米数）、segment_b_m（订单 B 单段米数）、reserve_m（保留米数）、
available_m（分配后可用米数）、shortage_m（新订单缺口，足够时为 0）。""",
        "capabilities": {"native_mount": True, "tools": ["unit_convert", "calculator"]},
        "chain_inputs": (3.75, 0.19),
        "expected": {"stock_m": 3750, "segment_b_m": 190, "reserve_m": 225,
                     "available_m": 255, "shortage_m": 65},
    },
    "audit": {
        "id": AUDIT_CASE,
        "label": "多规则批量审计",
        "system_prompt": AUDIT_PROMPT,
        "task": AUDIT_TASK,
        "capabilities": {},
    },
}

CASES["intake-b"] = {
    **CASES["intake"], "id": "purchase-intake-v2",
    "task": CASES["intake"]["task"].replace("PO-7429", "PO-3182").replace("罗颖", "林佳")
    .replace("9 台，每台 4350", "7 台，每台 4190").replace("12月3日", "12月8日"),
    "expected": {**CASES["intake"]["expected"], "order_id": "PO-3182", "requester": "林佳", "quantity": 7,
                 "unit_price_yuan": 4190, "delivery_date": "2026-12-08"},
}
CASES["leave-b"] = {
    **CASES["leave"], "id": "leave-policy-v2",
    "task": CASES["leave"]["task"].replace("2022-02-01", "2019-02-01").replace("4 天", "5 天")
    .replace("2.5 天", "3 天"),
    "expected": {**CASES["leave"]["expected"], "annual_days": 15, "carry_remaining": 2, "current_remaining": 15},
}
CASES["chain-b"] = {
    **CASES["chain"], "id": "unit-tool-chain-v2",
    "task": CASES["chain"]["task"].replace("3.75 km", "4.25 km").replace("0.19 km", "0.24 km")
    .replace("320 m", "600 m"),
    "chain_inputs": (4.25, 0.24),
    "expected": {"stock_m": 4250, "segment_b_m": 240, "reserve_m": 255, "available_m": 475, "shortage_m": 125},
}


def replan_case(identifier, first_capacity, backup_capacity, demand, late_demand):
    return {
        "id": identifier, "label": "多步计划与变更重算", "system_prompt": JSON_PROMPT,
        "task": (
            f"上午安排仓库调运。主车可送 {first_capacity} 箱，第一批需求 {demand} 箱。"
            "先用 calculator 计算主车装货后的余量，保留结果。"
            f"等 calculator 返回后，发起下一轮工具请求，调用 dispatch_update 查询任务 {identifier} 的最新调度。"
            "把刚才计算工具实际返回的主车空位填入 initial_free。"
            "等调度更新返回后，按新约束选择承运车辆，再调用 calculator 计算车辆空位。"
            "输出 JSON：initial_free（最初主车空位）、backup_free（更新后的备车空位）、"
            'revised_vehicle（值为 "backup"）、total_delivered（合计送达箱数）。'
        ),
        "capabilities": {"native_mount": True, "tools": ["calculator", "dispatch_update"]},
        "expected": {"initial_free": first_capacity - demand, "backup_free": backup_capacity - late_demand,
                     "revised_vehicle": "backup", "total_delivered": demand + late_demand},
        "planning_evidence": {"initial_inputs": (first_capacity, demand), "initial_result": first_capacity - demand,
                              "revised_inputs": (backup_capacity, late_demand),
                              "revised_result": backup_capacity - late_demand, "ticket": identifier},
    }


CASES["replan"] = replan_case("dispatch-replan-v1", 90, 58, 72, 41)
CASES["replan-b"] = replan_case("dispatch-replan-v2", 126, 70, 99, 52)
PAIRED_CASES = ("intake", "intake-b", "leave", "leave-b", "chain", "chain-b", "replan", "replan-b")
CASES_BY_TASK = {case["task"]: case for case in CASES.values()}


def field_checks(answer, expected):
    if not isinstance(answer, dict):
        answer = {}
    return {key: key in answer and type(answer[key]) is type(value) and answer[key] == value
            for key, value in expected.items()} | {"keys": answer.keys() == expected.keys()}
