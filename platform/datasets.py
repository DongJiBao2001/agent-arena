# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Portable benchmark cases, deterministic grading and persisted batch progress."""
import json
import re
import time
import uuid
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, ValidationError, model_validator

from evaluation import _tool_results, run_ok
from parallel_audit import parse_json
from resource_files import RESOURCE_DIR, write_json

ROOT = RESOURCE_DIR
BYTES_LIMIT = 1_000_000
CASE_LIMIT = 50
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
CaseId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,100}$")]


class Checks(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    exact: ShortText | None = None
    contains: list[ShortText] = Field(default_factory=list, max_length=30)
    json_value: JsonValue = Field(default=None, alias="json")
    tools: list[ShortText] = Field(default_factory=list, max_length=20)
    knowledge_sources: list[ShortText] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def nonempty(self):
        if (self.exact is None and not self.contains and "json_value" not in self.model_fields_set
                and not self.tools and not self.knowledge_sources):
            raise ValueError("expected 至少包含 exact、contains、json、tools 或 knowledge_sources 中的一项")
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
    answer_correct = run_ok(result) and all(checks.values()) if checks else None
    required = expected.get("tools", [])
    trace = result.get("trace") or []
    tool_checks = {f"tool:{name}": any(True for _ in _tool_results(trace, name)) for name in required}
    source_checks = {}
    if expected.get("knowledge_sources"):
        evidence = list(_tool_results(trace, "search_knowledge"))
        if resource_mode == "egress":
            evidence.extend(
                text for entry in trace
                for text in (entry.get("system_all") or [str(entry.get("system") or "")])
                if "# 参考知识（来自共享知识库" in text
            )
        source_checks = {
            f"knowledge:{source}": any(f"[{source}]" in text for text in evidence)
            for source in expected["knowledge_sources"]
        }
    resource_checks = tool_checks | source_checks
    resources = all(resource_checks.values()) if resource_checks else None
    checks.update(resource_checks)
    return {"case": f"dataset-{dataset_id}-{case['id']}", "checks": checks,
            "answer_correct": answer_correct, "resources_verified": resources,
            "passed": run_ok(result) and all(checks.values())}


def case_summary(record, case_id):
    entries = []
    for result in record["results"]:
        trace = result.get("trace_summary") or {}
        entries.append({
            "framework": result["framework"], "ok": result["ok"],
            "elapsed_s": result.get("elapsed_s"),
            "tokens": trace.get("total_tokens"), "llm_calls": trace.get("llm_calls"),
            "tool_calls": trace.get("tool_calls"), "evaluation": result["evaluation"],
        })
    return {"id": case_id, "run_id": record["id"], "results": entries}


def public_run(record, detail=False):
    public = {key: value for key, value in record.items() if key not in {"cases", "owner"}}
    public["completed"] = len(record["cases"])
    if detail:
        public["cases"] = record["cases"]
        summary = {}
        for framework in record["frameworks"]:
            rows = [result for case in record["cases"] for result in case["results"]
                    if result["framework"] == framework]
            metrics = {}
            for field in ("elapsed_s", "tokens", "llm_calls", "tool_calls"):
                numbers = [row[field] for row in rows if row[field] is not None]
                metrics[field] = {"average": round(sum(numbers) / len(numbers), 2) if numbers else None,
                                  "samples": len(numbers)}
            summary[framework] = {"passed": sum(row["evaluation"]["passed"] for row in rows),
                                  "completed": len(rows), "metrics": metrics}
        public["summary"] = summary
    return public
