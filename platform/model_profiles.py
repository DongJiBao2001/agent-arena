# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Browser-owned model configurations and controlled upstream requests."""
import hashlib
import ipaddress
import json
import os
import re
import socket
import threading
import uuid
from secrets import token_hex
from urllib.parse import urlsplit, urlunsplit

import httpx
from cryptography.fernet import Fernet

from resource_files import RESOURCE_DIR, write_json

ROOT = RESOURCE_DIR / "models"
COOKIE = "arena_workspace"
_lock = threading.RLock()


def owner_of(token):
    if not token or not re.fullmatch(r"[0-9a-f]{64}", token):
        return None
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def memory_path(owner):
    return ROOT / owner / "memory" / "store.json"


def session(request, response):
    token = request.cookies.get(COOKIE)
    owner = owner_of(token)
    if owner is None:
        token = token_hex(32)
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", max_age=365 * 24 * 60 * 60)
        owner = owner_of(token)
    response.headers["Cache-Control"] = "no-store"
    return owner


def _cipher():
    key = os.getenv("ARENA_MODEL_ENCRYPTION_KEY")
    if key:
        return Fernet(key.encode("ascii"))
    # The local runtime keeps its key separate from all profile JSON files.
    path = ROOT.parent / ".model-encryption-key"
    with _lock:
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "wb") as file:
                    file.write(Fernet.generate_key())
        return Fernet(path.read_bytes().strip())


def normalize_url(value, kind="chat"):
    try:
        url = urlsplit(value.strip())
        port = url.port
    except ValueError as exc:
        raise ValueError("API 地址格式有误") from exc
    if (url.scheme not in {"https", "http"} or not url.hostname or url.username is not None
            or url.query or url.fragment or port == 0 or "\\" in value):
        raise ValueError("请输入不带用户名、查询参数或片段的 API 地址")
    if url.scheme != "https" and url.hostname.lower() not in trusted_hosts():
        raise ValueError("API 地址需要使用 HTTPS，本地服务可由管理员加入可信主机")
    try:
        host = url.hostname.encode("idna").decode("ascii")
        httpx.URL(value.strip())
    except (UnicodeError, httpx.InvalidURL) as exc:
        raise ValueError("API 地址格式有误") from exc
    netloc = f"[{host}]" if ":" in host else host
    if port:
        netloc = f"{netloc}:{port}"
    endpoint = "/embeddings" if kind == "embedding" else "/chat/completions"
    other_endpoint = "/chat/completions" if kind == "embedding" else "/embeddings"
    path = url.path.rstrip("/")
    if path.endswith(other_endpoint):
        raise ValueError("API 地址与模型类型不匹配，请填写 API 基础地址")
    path = path.removesuffix(endpoint)
    return urlunsplit((url.scheme, netloc, path, "", ""))


def trusted_hosts():
    return {host.strip().lower() for host in os.getenv("ARENA_MODEL_TRUSTED_HOSTS", "").split(",") if host.strip()}


def _safe_address(url):
    allowed = url.host.lower() in trusted_hosts()
    try:
        addresses = socket.getaddrinfo(url.host, url.port or (443 if url.scheme == "https" else 80),
                                       type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError("无法解析模型 API 主机") from exc
    ips = [ipaddress.ip_address(record[4][0]) for record in addresses]
    if not ips or (not allowed and any(not ip.is_global or ip.is_multicast for ip in ips)):
        raise ValueError("模型 API 主机解析到非公网地址，需要管理员加入可信主机")
    return str(ips[0])


def _post(client, profile, endpoint, payload):
    url = httpx.URL(profile["base_url"] + endpoint)
    # Connect only to the IP just checked. Keep the provider host for TLS and HTTP.
    target = url.copy_with(host=_safe_address(url))
    headers = {"Host": url.netloc.decode("ascii")}
    if profile["api_key"]:
        headers["Authorization"] = "Bearer " + profile["api_key"]
    return client.post(target, json=payload, headers=headers, extensions={"sni_hostname": url.raw_host.decode("ascii")})


def post_chat(client, profile, payload):
    return _post(client, profile, "/chat/completions", payload)


def post_embeddings(client, profile, texts):
    return _post(client, profile, "/embeddings", {"model": profile["model"], "input": texts})


def _path(owner, model_id):
    if not owner or not re.fullmatch(r"[a-f0-9]{24}", model_id):
        raise FileNotFoundError(model_id)
    return ROOT / owner / f"{model_id}.json"


def list_models(owner):
    if not owner:
        return []
    records = []
    for path in (ROOT / owner).glob("*.json"):
        try:
            records.append(public(json.loads(path.read_text(encoding="utf-8"))))
        except FileNotFoundError:
            continue
    return sorted(records, key=lambda model: (model["name"].casefold(), model["id"]))


def public(model):
    return {key: model[key] for key in ("id", "name", "model", "base_url")} | {
        "has_key": bool(model.get("encrypted_key")),
        "kind": model.get("kind", "chat"),
    }


def create(owner, name, model, url, api_key, kind="chat"):
    url = normalize_url(url, kind)
    if not name.strip() or not model.strip():
        raise ValueError("请输入配置名称和模型 ID")
    if any(not 33 <= ord(character) <= 126 for character in api_key):
        raise ValueError("API 密钥格式有误")
    with _lock:
        if len(list_models(owner)) >= 30:
            raise ValueError("每个浏览器最多保存 30 个模型配置")
        record = {"id": uuid.uuid4().hex[:24], "name": name.strip(), "model": model.strip(),
                  "base_url": url, "kind": kind, "encrypted_key": _cipher().encrypt(api_key.encode("ascii")).decode("ascii")
                  if api_key else ""}
        write_json(_path(owner, record["id"]), record)
    return public(record)


def load(owner, model_id):
    record = json.loads(_path(owner, model_id).read_text(encoding="utf-8"))
    encrypted = record.pop("encrypted_key", "")
    record["api_key"] = _cipher().decrypt(encrypted.encode("ascii")).decode("ascii") if encrypted else ""
    record.setdefault("kind", "chat")
    return record


def delete(owner, model_id):
    _path(owner, model_id).unlink()


def check(profile):
    with httpx.Client(timeout=20, follow_redirects=False, trust_env=False) as client:
        response = post_chat(client, profile, {"model": profile["model"], "stream": False,
                                            "messages": [{"role": "user", "content": "Reply with only OK."}]})
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        if not isinstance(message, dict):
            raise ValueError("服务响应缺少 Chat Completions 消息")
