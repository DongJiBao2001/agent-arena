# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Atomic writes for files shared by the Arena and MCP processes."""
import json
import os
import tempfile
from pathlib import Path

RESOURCE_DIR = Path(os.environ.get("ARENA_RESOURCE_DIR") or Path(__file__).resolve().parent / "resources")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as file:
            pending = Path(file.name)
            file.write(text)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, allow_nan=False))
