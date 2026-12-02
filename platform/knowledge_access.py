# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Run-scoped retrieval shared by both MCP and central tool adapters."""
import json
import os
import urllib.request
from contextlib import contextmanager
from secrets import token_urlsafe

_active = {}


@contextmanager
def lease(kb_ids, profile):
    if not kb_ids:
        yield None
        return
    ticket = token_urlsafe(24)
    _active[ticket] = (tuple(kb_ids), profile)
    try:
        yield ticket
    finally:
        _active.pop(ticket, None)


def search(query, *, kb_ids, profile, kb_id=None, top_k=5):
    from capabilities import search_kb

    if profile is None:
        hits = search_kb(query, kb_id=kb_id, top_k=top_k, kb_ids=kb_ids)
        return {"hits": hits, "backend": {"backend": "lexical", "last_error": None}}

    import httpx
    from embedder import ProfileEmbedder

    with httpx.Client(timeout=20, follow_redirects=False, trust_env=False) as client:
        embed = ProfileEmbedder(client, profile)
        hits = search_kb(query, kb_id=kb_id, top_k=top_k, kb_ids=kb_ids, embedding=embed,
                         cache_id=profile["id"])
    return {"hits": hits, "backend": {"backend": profile["model"], "last_error": embed.last_error,
                                      "dimensions": embed.dimensions}}


def search_leased(ticket, query, kb_id, top_k):
    kb_ids, profile = _active[ticket]
    return search(query, kb_ids=kb_ids, profile=profile, kb_id=kb_id, top_k=top_k)


def remote_search(ticket, query, kb_id, top_k):
    base = os.getenv("ARENA_KNOWLEDGE_URL", "http://127.0.0.1:8010").rstrip("/")
    request = urllib.request.Request(
        base + "/internal/knowledge/search",
        data=json.dumps({"query": query, "kb_id": kb_id, "top_k": top_k}).encode("utf-8"),
        headers={"Authorization": "Bearer " + ticket, "Content-Type": "application/json"},
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=120) as response:
            return json.load(response)
    except (OSError, ValueError) as exc:
        raise RuntimeError("当前运行的知识库检索服务不可用") from exc
