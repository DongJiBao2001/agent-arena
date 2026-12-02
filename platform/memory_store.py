# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Shared memory store for the MemoryMiddleware.

Design reference: AgentScope long-term memory (record -> retrieve -> inject),
but framework-agnostic: everything happens at the transport layer.

- Scope: memories are bucketed by a scope key (default "global", or the
  run id / user id passed via middleware config), so different tasks or
  users never leak into each other.
- Record: after a conversation's final LLM response, the (task, answer)
  pair is stored with a timestamp. Extraction is heuristic (no extra LLM
  call): the first ~200 chars of the answer become the memory summary.
- Retrieve: CJK-bigram lexical overlap against the current task (same
  scorer as the knowledge layer's fallback); top-k injected into system.
"""
import json
import os
import re
import time
from pathlib import Path

from resource_files import write_json

STORE_PATH = Path(os.getenv("ARENA_MEMORY_STORE") or Path(__file__).resolve().parent / "memory_store.json")


def _load(path=None):
    path = path if path is not None else STORE_PATH
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {}


def _save(d, path=None):
    write_json(path if path is not None else STORE_PATH, d)


def _grams(text):
    t = text.lower()
    terms = set(re.findall(r"[a-z0-9]+", t))
    cjk = re.findall(r"[\u4e00-\u9fff]", t)
    for i in range(len(cjk) - 1):
        terms.add(cjk[i] + cjk[i + 1])
    terms.update(cjk)
    return terms


def record(scope, task, answer):
    """Store one conversation outcome as a memory item."""
    if not (task or "").strip() or not (answer or "").strip():
        return
    d = _load()
    items = d.setdefault(scope, [])
    # dedupe: same task already recorded -> refresh instead of duplicate
    items[:] = [x for x in items if x.get("task") != task]
    items.append({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": task[:300],
        "summary": answer.strip()[:200],
    })
    d[scope] = items[-50:]  # keep last 50 per scope
    _save(d)


def retrieve(scope, query, top_k=3):
    items = _load().get(scope, [])
    if not items:
        return []
    qg = _grams(query)
    if not qg:
        return []
    scored = []
    for it in items:
        g = _grams(it["task"] + " " + it["summary"])
        s = len(qg & g) / len(qg)
        if s > 0.15:
            scored.append((s, it))
    scored.sort(key=lambda x: -x[0])
    return [it for _, it in scored[:top_k]]


def memory_prompt(scope, query, top_k=3):
    hits = retrieve(scope, query, top_k)
    if not hits:
        return ""
    lines = ["# 历史记忆（此前交互的结论，可参考但注意时效）"]
    for it in hits:
        lines.append(f"- [{it['ts']}] 问：{it['task'][:80]}\n  答：{it['summary']}")
    return "\n".join(lines)


def list_scopes(path=None):
    return {k: len(v) for k, v in _load(path).items()}


def clear_scope(scope, path=None):
    d = _load(path)
    if scope in d:
        del d[scope]
        _save(d, path)
        return True
    return False
