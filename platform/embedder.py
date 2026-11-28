# -*- coding: utf-8 -*-
"""Embedding backend for knowledge-base retrieval.

Primary: SiliconFlow API, BAAI/bge-m3 (1024-dim, multilingual).
Fallback: none -> caller falls back to lexical (CJK bigram) scoring.

Vectors are cached inside each knowledge-base JSON keyed by chunk-text
hash, so a query only costs ONE embedding call (the query itself).
"""
import json
import os
import threading
import urllib.request

SILICONFLOW_URL = "https://api.siliconflow.cn/v1/embeddings"
SILICONFLOW_MODEL = "BAAI/bge-m3"

_lock = threading.Lock()
_last_error = None


def embed(texts):
    """Return list of vectors, or None on failure. Thread-safe."""
    global _last_error
    if not texts:
        return []
    key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not key:
        return None
    body = json.dumps({"model": SILICONFLOW_MODEL, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        SILICONFLOW_URL, data=body,
        headers={"Authorization": "Bearer " + key,
                 "Content-Type": "application/json"},
    )
    with _lock:
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read())
            _last_error = None
            return [item["embedding"] for item in d["data"]]
        except urllib.error.HTTPError as e:
            try:
                _last_error = f"HTTP {e.code}: {e.read()[:150].decode('utf-8', 'replace')}"
            except Exception:  # noqa: BLE001
                _last_error = f"HTTP {e.code}"
        except Exception as e:  # noqa: BLE001
            _last_error = f"{type(e).__name__}: {e}"
    return None


def backend_status():
    return {
        "backend": (f"siliconflow/{SILICONFLOW_MODEL}"
                    if os.environ.get("SILICONFLOW_API_KEY", "").strip() else "lexical"),
        "last_error": _last_error,
    }
