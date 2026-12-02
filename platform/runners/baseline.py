# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Baseline: raw OpenAI-compatible chat completion, no framework."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_and_emit, sync_client_kwargs  # noqa: E402


def main(cfg, trace):
    from openai import OpenAI

    # Baseline is the no-framework control: it has no native tool loop,
    # so native_mount cannot apply — keep the shared central loop (egress
    # injection) exactly as in non-native runs.
    caps = dict(cfg.get("capabilities") or {})
    if caps.get("native_mount"):
        caps.pop("native_mount")
        cfg = dict(cfg, capabilities=caps)

    client = OpenAI(
        base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=180,
        **sync_client_kwargs(cfg, trace),
    )
    resp = client.chat.completions.create(
        model=cfg["model"],
        messages=[
            {"role": "system", "content": cfg.get("system_prompt") or "You are a helpful assistant."},
            {"role": "user", "content": cfg["task"]},
        ],
    )
    answer = resp.choices[0].message.content or ""
    tokens = resp.usage.total_tokens if resp.usage else None
    return answer, tokens, None


if __name__ == "__main__":
    run_and_emit(main)
