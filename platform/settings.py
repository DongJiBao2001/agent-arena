# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

import os


def gateway_config():
    url = os.environ.get("ARENA_GATEWAY_URL", "").strip().rstrip("/")
    key = os.environ.get("ARENA_GATEWAY_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("请为命令行运行指定模型网关")
    return url, key
