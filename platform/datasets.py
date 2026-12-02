# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Portable benchmark cases, deterministic grading and persisted batch progress."""
import json
import re
import time
import uuid
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, ValidationError, model_validator

from evaluation import document_evidence, grade_result, resource_check, tool_evidence
from experiments import paired_deltas, percentile
from parallel_audit import parse_json
from resource_files import RESOURCE_DIR, write_json
from trace_timing import argument_key, result_key

ROOT = RESOURCE_DIR
BYTES_LIMIT = 1_000_000
CASE_LIMIT = 50
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
CaseId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,100}$")]


class ToolCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: CaseId
    tool: ShortText
    arguments: dict[str, JsonValue] | None = None
    result: ShortText | None = None
    count: int = Field(default=1, ge=1, le=20)
    after: list[CaseId] = Field(default_factory=list, max_length=20)


class Checks(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    exact: ShortText | None = None
    contains: list[ShortText] = Field(default_factory=list, max_length=30)
    json_value: JsonValue = Field(default=None, alias="json")
    tools: list[ShortText] = Field(default_factory=list, max_length=20)
    tool_evidence: list[ToolCheck] = Field(default_factory=list, max_length=20)
    knowledge_sources: list[ShortText] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def nonempty(self):
        if (self.exact is None and not self.contains and "json_value" not in self.model_fields_set
                and not self.tools and not self.knowledge_sources and not self.tool_evidence):
            raise ValueError("expected 至少需要一项答案或资源检查")
        seen = set()
        for step in self.tool_evidence:
            if step.id in seen or not set(step.after) <= seen:
                raise ValueError("tool_evidence 的 id 必须唯一，after 只能引用前面的检查")
            seen.add(step.id)
        return self


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: CaseId
    task: str = Field(min_length=1, max_length=30_000)
    expected: Checks


def _reject_constant(value):
    raise ValueError(f"JSON 数字无效：{value}")


def parse_cases(filename, content):
    if len(content.encode("utf-8")) > BYTES_LIMIT:
        raise ValueError("评测集最多 1 MB")
    content = content.lstrip("\ufeff")
    try:
        if filename.lower().endswith(".jsonl"):
            raw = [json.loads(line, parse_constant=_reject_constant)
                   for line in content.splitlines() if line.strip()]
        elif filename.lower().endswith(".json"):
            raw = json.loads(content, parse_constant=_reject_constant)
            if isinstance(raw, dict):
                raw = raw.get("cases")
        else:
            raise ValueError("上传 .json 或 .jsonl 文件")
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON 格式有误：{exc.msg}") from exc
    if not isinstance(raw, list) or not 1 <= len(raw) <= CASE_LIMIT:
        raise ValueError(f"评测集需要 1–{CASE_LIMIT} 条用例")
    cases = []
    ids = set()
    for index, item in enumerate(raw, 1):
        try:
            case = Case.model_validate(item)
        except ValidationError as exc:
            first = exc.errors(include_input=False)[0]
            location = ".".join(map(str, first["loc"]))
            raise ValueError(f"第 {index} 条用例 {location}：{first['msg']}") from exc
        if case.id in ids:
            raise ValueError(f"第 {index} 条用例 ID 重复：{case.id}")
        ids.add(case.id)
        cases.append(case.model_dump(by_alias=True, exclude_unset=True))
    return cases


def _path(kind, identifier):
    if not re.fullmatch(r"[a-f0-9]{12}", identifier):
        raise FileNotFoundError(identifier)
    return ROOT / kind / f"{identifier}.json"


def read(kind, identifier):
    return json.loads(_path(kind, identifier).read_text(encoding="utf-8"))


def write(kind, record):
    write_json(_path(kind, record["id"]), record)


def public_dataset(record):
    return {key: record[key] for key in ("id", "name", "created_at")} | {"count": len(record["cases"])}


def register(name, filename, content, owner=None):
    record = {"id": uuid.uuid4().hex[:12], "name": name, "created_at": time.time(),
              "cases": parse_cases(filename, content)}
    if owner:
        record["owner"] = owner
    write("datasets", record)
    return public_dataset(record)


def catalog(kind):
    records = []
    for path in (ROOT / kind).glob("*.json"):
        try:
            records.append(read(kind, path.stem))
        except FileNotFoundError:
            continue
    return sorted(records, key=lambda record: record["created_at"], reverse=True)


def _same_json(actual, expected):
    # JSON numbers use value equality. Booleans and numbers are distinct.
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same_json(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(_same_json(a, b) for a, b in zip(actual, expected))
    return actual == expected


def grade(dataset_id, case, result, resource_mode=None):
    expected = case["expected"]
    checks = {}
    answer = str(result.get("answer") or "").strip()
    if "exact" in expected:
        checks["exact"] = answer == expected["exact"]
    if expected.get("contains"):
        checks["contains"] = all(fragment in answer for fragment in expected["contains"])
    if "json" in expected:
        try:
            checks["json"] = _same_json(parse_json(answer), expected["json"])
        except (TypeError, ValueError):
            checks["json"] = False
    required = expected.get("tools", [])
    trace = result.get("trace") or []
    resources = {f"tool:{name}": resource_check(bool(tool_evidence(trace, name)), trace) for name in required}
    matches = {}
    for step in expected.get("tool_evidence", []):
        dependencies = [matches[key] for key in step.get("after") or []]
        matched = [entry for entry in tool_evidence(trace, step["tool"])
                   if (step.get("arguments") is None or entry.get("arguments_digest") == argument_key(step["arguments"]))
                   and (step.get("result") is None or entry.get("result_digest") == result_key(step["result"]))
                   and all(previous and all(pre.get("end_s") is not None and entry.get("start_s") is not None
                                           and pre["end_s"] <= entry["start_s"] for pre in previous)
                           for previous in dependencies)]
        passed = len(matched) == step.get("count", 1)
        matches[step["id"]] = matched if passed else []
        resources[f"execution:{step['id']}"] = resource_check(passed, trace)
    sources = {f"{item.get('kb_name')} / {item.get('doc')}" for item in document_evidence(trace, resource_mode)}
    resources.update({f"knowledge:{name}": resource_check(name in sources, trace)
                      for name in expected.get("knowledge_sources", [])})
    return grade_result(f"dataset-{dataset_id}-{case['id']}", result, checks, resources)


def case_summary(record, case_id):
    entries = []
    for result in record["results"]:
        trace = result.get("trace_summary") or {}
        entries.append({
            "framework": result["framework"], "ok": result["ok"],
            "execution": result.get("execution"), "status": result.get("status"),
            "end_to_end_s": result.get("end_to_end_s"),
            "elapsed_s": result.get("elapsed_s"),
            "tokens": trace.get("total_tokens"), "llm_calls": trace.get("llm_calls"),
            "gateway_attempts": trace.get("gateway_attempts"),
            "tool_calls": trace.get("tool_calls"), "evaluation": result["evaluation"],
        })
    return {"id": case_id, "run_id": record["id"], "results": entries,
            "experiment": record.get("experiment"), "comparable": record.get("comparable", True)}


def public_run(record, detail=False):
    public = {key: value for key, value in record.items() if key not in {"cases", "owner"}}
    public["completed"] = len(record["cases"])
    if detail:
        public["cases"] = record["cases"]
        public["paired_deltas"] = paired_deltas(record["cases"])
        summary = {}
        for framework in record["frameworks"]:
            rows = [result for case in record["cases"] if not (case.get("experiment") or {}).get("warmup")
                    and case.get("comparable", True) for result in case["results"]
                    if result["framework"] == framework]
            track = (record.get("schedule") or {}).get("track")
            passing = [row for row in rows if row["evaluation"]["passed"] and (
                track is None or (row.get("execution") or {}).get("track") == track)]
            metrics = {}
            for field in ("end_to_end_s", "elapsed_s", "tokens", "llm_calls", "gateway_attempts", "tool_calls"):
                numbers = [row[field] for row in passing if row.get(field) is not None]
                metrics[field] = {"average": round(sum(numbers) / len(numbers), 2) if numbers else None,
                                  "samples": len(numbers), "p50": percentile(numbers, .5), "p90": percentile(numbers, .9)}
            summary[framework] = {"passed": sum(row["evaluation"]["passed"] for row in rows),
                                  "completed": len(rows), "metrics": metrics,
                                  "timeouts": sum(row.get("status") == "timeout" for row in rows)}
        public["summary"] = summary
    return public
