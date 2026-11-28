"""Resolve a trusted local Nexent model for the explicit benchmark command."""

import json
import subprocess
from urllib.parse import urlsplit


OUTLET_READER = """
import json
import sys
from infrastructure.agent_model_config import model_record_revision
from infrastructure.model_adapter import restore_model_snapshot
from infrastructure.rdb.model_records import get_model_by_model_id

row = get_model_by_model_id(int(sys.argv[1]))
if not row or row["model_type"] not in {"llm", "chat"} or not row.get("api_key"):
    raise SystemExit(1)
profile = restore_model_snapshot(row, row["tenant_id"])
if (not profile or profile.bindings.protocol.ref != "openai_chat_completions"
        or profile.bindings.auth.ref != "bearer_token_v1"
        or profile.capabilities.tools.status != "supported" or row.get("http_headers")
        or not profile.connection.ssl_verify):
    raise SystemExit(1)
print("ARENA_OUTLET=" + json.dumps({
    "model": profile.identity.request_model_id,
    "base_url": profile.connection.base_url,
    "api_key": row["api_key"],
    "timeout": profile.connection.timeout_seconds,
    "revision": model_record_revision(row),
}))
"""


def load_outlet(container, model_id):
    process = subprocess.run(
        ["docker", "exec", container, "python", "-c", OUTLET_READER, str(model_id)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=30,
    )
    for line in reversed(process.stdout.splitlines()):
        if process.returncode == 0 and line.startswith("ARENA_OUTLET="):
            outlet = json.loads(line.removeprefix("ARENA_OUTLET="))
            url = urlsplit(outlet["base_url"])
            if url.scheme == "https" and url.hostname and not (url.username or url.password or url.query or url.fragment):
                return outlet
            break
    raise RuntimeError("无法读取支持工具调用、使用 HTTPS Bearer 鉴权的 Nexent Chat Completions 模型")
