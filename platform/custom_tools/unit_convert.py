# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Demo custom tool: drop-in auto-discovery (no adapter code needed)."""


def _unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    table = {
        ("km", "m"): 1000, ("m", "cm"): 100, ("kg", "g"): 1000,
        ("h", "min"): 60, ("min", "s"): 60, ("元", "角"): 10,
    }
    factor = table.get((from_unit, to_unit))
    if factor is None:
        rev = table.get((to_unit, from_unit))
        if rev is None:
            return f"error: unsupported conversion {from_unit}->{to_unit}"
        factor = 1 / rev
    return f"{value} {from_unit} = {value * factor:g} {to_unit}"


TOOL = {
    "description": "常用单位换算（km/m/cm、kg/g、h/min/s、元/角）",
    "parameters": {
        "type": "object",
        "properties": {
            "value": {"type": "number", "description": "数值"},
            "from_unit": {"type": "string", "description": "源单位"},
            "to_unit": {"type": "string", "description": "目标单位"},
        },
        "required": ["value", "from_unit", "to_unit"],
    },
    "fn": _unit_convert,
}