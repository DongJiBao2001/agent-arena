# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Deterministic updates for the dispatch planning benchmark."""
import json

UPDATES = {
    "dispatch-replan-v1": (18, 58, 41),
    "dispatch-replan-v2": (27, 70, 52),
}


def _dispatch_update(ticket: str, initial_free: int) -> str:
    if ticket not in UPDATES:
        return "error: unknown dispatch ticket"
    expected, capacity, demand = UPDATES[ticket]
    if initial_free != expected:
        return "error: initial_free must match the initial calculator result"
    return json.dumps({"main_locked": True, "backup_capacity": capacity, "late_demand": demand,
                       "required_vehicle": "backup"}, sort_keys=True)


TOOL = {
    "description": "读取已知调运任务的最新调度约束，返回新增需求、车辆选择和备车容量。",
    "parameters": {"type": "object", "properties": {"ticket": {"type": "string"},
                                                  "initial_free": {"type": "integer"}},
                   "required": ["ticket", "initial_free"]},
    "fn": _dispatch_update,
}
