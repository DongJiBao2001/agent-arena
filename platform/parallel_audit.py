# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Synthetic reimbursement audit with three independent evidence packets."""

import json


CASE_ID = "reimbursement-parallel-audit-v1"

AMOUNTS = """核对金额。每行是 单号|晚数|单价|申报金额。逐行计算 晚数×单价。
返回 expected_total、claimed_total 和 mismatches。mismatches 只列不同的单号，值为申报金额减应付金额。
A01|3|480|1440
A02|2|390|790
A03|4|525|2100
A04|1|315|305
A05|5|420|2100
A06|2|560|1100
A07|6|275|1650
A08|3|640|1920
A09|4|350|1450
A10|1|690|690
A11|7|285|1995
A12|2|450|900"""

POLICY = """核对政策例外。每行是 单号|城市级别|每晚金额|事先批准|凭证完整|行程结束到提交的工作日数。
一线、二线、县城限额分别是 500、400、300。事先批准时限额仅加 100。金额严格超过限额记 over_cap。
凭证不完整记 missing_receipt。超过 15 个工作日记 late。同一行可同时有多个原因。
返回以单号为键、原因代码数组为值的对象。只列有例外的行。
P01|一线|500|否|是|15
P02|一线|590|是|是|12
P03|一线|610|是|否|16
P04|二线|401|否|是|2
P05|二线|500|是|否|15
P06|县城|300|否|否|20
P07|县城|401|是|是|15
P08|二线|380|否|是|18
P09|一线|540|否|否|14
P10|县城|399|是|是|9
P11|一线|600|是|是|16
P12|二线|405|是|是|4"""

INVOICES = """发票查重。每行是 记录号|开票方税号|发票号码|状态。
只考虑有效记录。税号和发票号码分别去掉空格及短横线，再转大写。
两个字段都相同才算重复。返回重复组数组，每组包含所有重复记录号，组与组内顺序任意。
I01|CN-A1| INV-009|有效
I02|cna1|inv009|有效
I03|CN-A1|INV009|作废
I04|CN-B2|INV009|有效
I05|CN C3|K-0012|有效
I06|CN-C3|k0012|有效
I07|cnc3|K0 012|有效
I08|CN-C3|K0013|有效
I09|CN-D4|X-700|作废
I10|CN-D4|x700|有效
I11|CN-E5| z-77|有效
I12|cn e5|Z77|有效"""

PACKETS = {"amounts": AMOUNTS, "policy": POLICY, "invoices": INVOICES}
SYSTEM_PROMPT = "你是差旅审计员。只根据给出的数据处理审计，严格返回要求的 JSON，不带解释或 Markdown。"
TASK = ("完成三项独立的差旅审计。输出一个 JSON 对象，键为 amounts、policy、invoices。\n\n"
        + "\n\n".join(f"【{key}】\n{packet}" for key, packet in PACKETS.items()))

EXPECTED_AMOUNTS = {
    "expected_total": 16410, "claimed_total": 16440,
    "mismatches": {"A02": 10, "A04": -10, "A06": -20, "A09": 50},
}
EXPECTED_POLICY = {
    "P03": ["late", "missing_receipt", "over_cap"],
    "P04": ["over_cap"],
    "P05": ["missing_receipt"],
    "P06": ["late", "missing_receipt"],
    "P07": ["over_cap"],
    "P08": ["late"],
    "P09": ["missing_receipt", "over_cap"],
    "P11": ["late"],
}
EXPECTED_INVOICES = [["I01", "I02"], ["I05", "I06", "I07"], ["I11", "I12"]]


def parse_json(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1][:-3].strip()
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("JSON contains a duplicate key")
        return obj

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)


def audit_checks(answer):
    try:
        data = parse_json(answer)
    except (TypeError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    policy = data.get("policy")
    invoices = data.get("invoices")
    amounts = data.get("amounts")
    return {
        "keys": data.keys() == PACKETS.keys(),
        "amounts": amounts == EXPECTED_AMOUNTS and all(
            type(value) is int for key, value in amounts.items() if key != "mismatches"
        ) and all(type(value) is int for value in amounts["mismatches"].values()),
        "policy": isinstance(policy, dict)
        and all(isinstance(codes, list) and all(isinstance(code, str) for code in codes)
                for codes in policy.values())
        and {key: sorted(codes) for key, codes in policy.items()} == EXPECTED_POLICY,
        "invoices": isinstance(invoices, list)
        and all(isinstance(group, list) and all(isinstance(row, str) for row in group) for group in invoices)
        and sorted(sorted(group) for group in invoices) == EXPECTED_INVOICES,
    }
