"""Ephemeral Chat Completions relay that keeps upstream secrets out of runners."""
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import token_urlsafe

import httpx


def _redact(data, secret):
    if isinstance(data, str):
        if data == secret:
            return "[redacted]"
        return data.replace(secret, "[redacted]") if len(secret) >= 8 else data
    if isinstance(data, dict):
        return {key: _redact(value, secret) for key, value in data.items()}
    if isinstance(data, list):
        return [_redact(item, secret) for item in data]
    return data


def _default_post(client, outlet, payload):
    return client.post(outlet["base_url"].rstrip("/") + "/chat/completions", json=payload,
                       headers={"Authorization": "Bearer " + outlet["api_key"]})


@contextmanager
def model_relay(outlet, *, post=_default_post, trust_env=True):
    token = token_urlsafe(24)
    with httpx.Client(timeout=outlet.get("timeout") or 120, follow_redirects=False, trust_env=trust_env) as client:
        class Relay(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + token:
                    self.send_error(403)
                    return
                try:
                    payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if payload.get("model") != outlet["model"] or payload.get("stream"):
                        self.send_error(400)
                        return
                except (KeyError, AttributeError, TypeError, ValueError):
                    self.send_error(400)
                    return
                try:
                    response = post(client, outlet, payload)
                    status = response.status_code
                    if response.is_success:
                        data = response.json()
                        if outlet["api_key"]:
                            data = _redact(data, outlet["api_key"])
                    elif response.is_redirect:
                        status, data = 502, {"error": {"message": "模型服务返回重定向"}}
                    else:
                        data = {"error": {"message": f"模型服务返回 HTTP {status}"}}
                except (httpx.HTTPError, ValueError) as exc:
                    status = 502
                    data = {"error": {"message": str(exc) if type(exc) is ValueError and str(exc).startswith("模型 API")
                                      else "无法读取模型服务的 Chat Completions 响应"}}
                content = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

        with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as relay:
            thread = threading.Thread(target=relay.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{relay.server_port}/v1", token
            finally:
                relay.shutdown()
                thread.join()
