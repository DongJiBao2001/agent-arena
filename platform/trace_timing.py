# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Monotonic spans shared by local runners and the Arena MCP process."""
import hashlib
import json
import re
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from resource_files import RESOURCE_DIR

CAPTURE_DIR = RESOURCE_DIR / "mcp-trace"
CAPTURE_ID = re.compile(r"[a-f0-9]{32}-[a-z0-9_]{8}")
MEASUREMENT = "gateway-v3"
EXECUTION_SOURCES = {"central", "mcp", "sdk"}


def is_model_step(entry):
    return entry.get("kind") in (None, "model")


def tool_ok(result):
    return not str(result).lstrip().lower().startswith("error:")


def timing(start, end, source):
    return {"_started_at": start, "_ended_at": end, "timing_source": source,
            "elapsed_s": round(end - start, 6)}


def argument_payload(arguments):
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except ValueError:
            pass
    return arguments


def argument_key(arguments):
    canonical = json.dumps(argument_payload(arguments) or {}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def result_key(result):
    return hashlib.sha256(result.encode("utf-8")).hexdigest()


def tool_parent(trace, framework, name, call_id):
    candidates = [entry for entry in trace if is_model_step(entry) and entry.get("framework") == framework
                  and any(call.get("id") == call_id and (call.get("function") or {}).get("name") == name
                          for call in entry.get("tool_calls") or [])]
    return candidates[0].get("seq") if call_id and len(candidates) == 1 else None


@contextmanager
def capture_native(cfg):
    if not (cfg.get("capabilities") or {}).get("native_mount") or not (cfg.get("middlewares") or {}).get("tracing", True):
        yield cfg, None
        return
    try:
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        capture = tempfile.TemporaryDirectory(prefix=uuid4().hex + "-", dir=CAPTURE_DIR, ignore_cleanup_errors=True)
    except OSError:
        yield cfg, None
        return
    with capture as directory:
        path = Path(directory)
        yield dict(cfg, trace_capture=path.name), path


def record_mcp(capture_id, name, arguments, result, start, end, sources=None, skip_reason=None):
    if not capture_id or not CAPTURE_ID.fullmatch(capture_id):
        return
    execution_id = uuid4().hex
    path = CAPTURE_DIR / capture_id / f"{execution_id}.json"
    try:
        with path.open("x", encoding="utf-8") as file:
            json.dump({
                "kind": "tool", "tool": name, "arguments": json.dumps(arguments, ensure_ascii=False)[:200],
                "execution_id": execution_id if skip_reason is None else None, "knowledge_sources": sources or [],
                "_argument_key": argument_key(arguments), "_arguments": arguments,
                "result": result[:400], "result_digest": result_key(result), "native": True,
                "tool_ok": not skip_reason and tool_ok(result), "skip_reason": skip_reason,
                **timing(start, end, "skipped" if skip_reason else "mcp"),
            }, file, ensure_ascii=False)
    except OSError:
        # The tracking directory may already be gone if the runner was stopped.
        pass


def _read_spans(capture):
    spans = []
    if capture:
        for path in capture.glob("*.json"):
            try:
                spans.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
    return sorted(spans, key=lambda span: span["_started_at"])


def _matches_tool(observed, measured, by_seq):
    name = observed.get("tool") or ""
    actual = measured["tool"]
    if name != actual and not name.endswith(("_" + actual, "/" + actual)):
        return False
    if observed.get("_argument_key") != measured["_argument_key"]:
        sent = observed.get("_arguments_with_defaults_omitted")
        received = measured.get("_arguments")
        if not isinstance(sent, dict) or not isinstance(received, dict) or not sent.keys() <= received.keys():
            return False
        if argument_key({key: received[key] for key in sent}) != observed["_argument_key"]:
            return False
    parent = by_seq.get(observed.get("parent_seq"), {})
    return (parent.get("_ended_at", 0) <= measured["_started_at"]
            and measured["_ended_at"] <= observed.get("_observed_at", float("inf")))


def finish_trace(trace, origin, capture=None):
    entries = [dict(entry) for entry in trace]
    by_seq = {entry["seq"]: entry for entry in entries if "seq" in entry}
    observed = [entry for entry in entries if entry.get("timing_source") in {"observed", "sdk"}]
    spans = _read_spans(capture)
    matches = [[entry for entry in observed if _matches_tool(entry, span, by_seq)] for span in spans]
    candidate_uses = Counter(id(entry) for matches_for_span in matches for entry in matches_for_span)
    matched = set()
    for span, candidates in sorted(zip(spans, matches), key=lambda pair: len(pair[1])):
        span["association"] = "unlinked"
        available = [entry for entry in candidates if id(entry) not in matched]
        if available:
            matched.add(id(available[0]))
            parents = {entry.get("parent_seq") for entry in candidates}
            if len(parents) == 1 and None not in parents:
                span["parent_seq"] = parents.pop()
                span["framework"] = by_seq[span["parent_seq"]].get("framework")
            if len(candidates) == 1 and candidate_uses[id(candidates[0])] == 1 and candidates[0].get("call_id"):
                span["call_id"] = candidates[0]["call_id"]
                span["association"] = "linked"
            elif candidates:
                span["association"] = "ambiguous"
    for entry in observed:
        if id(entry) not in matched and candidate_uses[id(entry)] and entry["timing_source"] == "sdk":
            entry["timing_source"] = "observed"
            entry["association"] = "ambiguous"
    entries = [entry for entry in entries if id(entry) not in matched] + spans

    entries.sort(key=lambda entry: entry.get("_started_at", entry.get("_observed_at", float("inf"))))
    new_seq = {entry["seq"]: i for i, entry in enumerate(entries, 1) if "seq" in entry}
    for i, entry in enumerate(entries, 1):
        start = entry.pop("_started_at", None)
        end = entry.pop("_ended_at", None)
        if start is not None and end is not None:
            entry["start_s"] = round(max(0, start - origin), 6)
            entry["end_s"] = round(max(0, end - origin), 6)
        entry.pop("_argument_key", None)
        arguments = entry.pop("_arguments", None)
        if entry.get("execution_id") and isinstance(arguments, dict):
            entry["arguments_digest"] = argument_key(arguments)
            if entry.get("tool") in {"calculator", "unit_convert"}:
                entry["verified_arguments"] = arguments
            elif entry.get("tool") == "load_skill" and isinstance(arguments.get("name"), str):
                entry["skill_name"] = arguments["name"]
        entry.pop("_arguments_with_defaults_omitted", None)
        entry.pop("_observed_at", None)
        if "parent_seq" in entry:
            entry["parent_seq"] = new_seq.get(entry["parent_seq"])
        entry["seq"] = i
    return entries


def executed_tools(trace, *, verified=False):
    """Yield each recorded execution once. Strict evidence requires a boundary-issued ID."""
    ids = set()
    for entry in trace:
        if entry.get("kind") != "tool" or entry.get("timing_source") not in EXECUTION_SOURCES:
            continue
        execution_id = entry.get("execution_id")
        if execution_id:
            if execution_id in ids:
                continue
            ids.add(execution_id)
        elif verified:
            continue
        yield entry


def llm_active_time(entries):
    """Union of the measured model intervals, including overlapping requests once."""
    if not entries or any(entry.get("start_s") is None or entry.get("end_s") is None for entry in entries):
        return None
    total = edge = 0
    for start, end in sorted((entry["start_s"], entry["end_s"]) for entry in entries):
        total += max(0, end - max(start, edge))
        edge = max(edge, end)
    return round(total, 6)


def summarize_trace(trace, enabled=True):
    """Count recorded gateway attempts, tool requests and executed tools separately."""
    models = [entry for entry in trace if is_model_step(entry)]
    tools = [entry for entry in trace if entry.get("kind") == "tool"]
    executed = list(executed_tools(trace))
    requests = [entry for entry in models if entry.get("gateway_attempt") == 1]
    usage = [(entry.get("tokens") or {}).get("total") for entry in models]
    expected = [value for entry, value in zip(models, usage) if entry.get("status") != 429 or value is not None]
    reported = [value for value in expected if type(value) is int and value >= 0]
    known = bool(trace) and enabled
    model_count = bool(models) and enabled
    durations = [entry.get("elapsed_s") for entry in models]
    return {
        "measurement": MEASUREMENT,
        "trace_state": ("recorded" if known else "missing") if enabled else "disabled",
        "llm_calls": len(requests) if model_count and all(entry.get("gateway_attempt") for entry in models) else None,
        "gateway_attempts": len(models) if model_count else None,
        "gateway_retries": sum((entry.get("gateway_attempt") or 0) > 1 for entry in models) if model_count else None,
        "gateway_failures": sum(bool(entry.get("error") or (entry.get("status") or 0) >= 400)
                                for entry in models) if model_count else None,
        "tool_requests": sum(len(entry.get("tool_calls") or []) for entry in models) if model_count else None,
        "tool_calls": len(executed) if known else None,
        "verified_tool_calls": sum(bool(entry.get("execution_id")) for entry in executed) if known else None,
        "tool_failures": sum(entry.get("tool_ok") is False for entry in executed) if known else None,
        "tool_observations": sum(entry.get("timing_source") == "observed" for entry in tools) if known else None,
        "tool_protocol_calls": sum(entry.get("timing_source") == "protocol" for entry in tools) if known else None,
        "tool_skipped": sum(entry.get("timing_source") == "skipped" for entry in tools) if known else None,
        "tools_used": [entry.get("tool") for entry in executed],
        "knowledge_lookups": sum(entry.get("kind") == "context" for entry in trace) if known else None,
        "total_tokens": sum(reported) if model_count and expected and len(reported) == len(expected) else None,
        "reported_tokens": sum(reported) if reported else None,
        "usage_reported": len(reported) if model_count else None,
        "usage_expected": len(expected) if model_count else None,
        "llm_time_s": round(sum(durations), 6) if model_count and all(isinstance(t, (int, float)) for t in durations) else None,
        "llm_active_s": llm_active_time(models) if model_count else None,
        "first_token_s": None,
        "stream_measurement": ("sdk_reconstructed" if any(entry.get("sdk_stream_requested") for entry in models)
                               else "buffered") if model_count else None,
    }
