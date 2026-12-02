# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Reproducibility receipts and statistics for matched benchmark blocks."""
import hashlib
import inspect
import itertools
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

from evaluation import GRADE_VERSION
from trace_timing import MEASUREMENT


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def code_revision(root):
    root = Path(root)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL,
                                       timeout=5).decode("utf-8")

    try:
        commit = git("rev-parse", "HEAD").strip()
        changed = sorted(set(git("diff", "--name-only", "-z", "HEAD").split("\0")
                             + git("ls-files", "--others", "--exclude-standard", "-z").split("\0")) - {""})
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "working_tree_digest": None}
    source = {}
    for name in changed:
        if Path(name).suffix not in {".py", ".js", ".html", ".css", ".toml", ".txt", ".yml", ".json"}:
            continue
        path = root / name
        if path.is_file() and not path.is_symlink():
            source[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            source[name] = None
    return {"commit": commit, "dirty": bool(changed), "working_tree_digest": digest(source) if changed else None}


def resource_snapshot(cap):
    from capabilities import SKILLS_DIR, TOOL_REGISTRY, _kb_path, list_skills, refresh_registry

    tools = set(cap.get("tools") or [])
    if cap.get("skills"):
        tools.add("load_skill")
    if cap.get("knowledge"):
        tools.add("search_knowledge")
    registry = refresh_registry() if tools else {}
    selected_tools = {}
    for name in sorted(tools):
        spec = registry.get(name)
        if not spec:
            selected_tools[name] = None
            continue
        implementation = inspect.getsource(spec["fn"]) if name in TOOL_REGISTRY else None
        selected_tools[name] = digest([spec["description"], spec["parameters"], implementation])
    wanted_skills = set(cap.get("skills") or [])
    available_skills = list_skills() if wanted_skills else []
    skills = {item["name"]: digest(item) for item in available_skills if item["name"] in wanted_skills}
    for name in wanted_skills:
        if name not in skills:
            skills[name] = None
            continue
        directory = SKILLS_DIR / name
        files = {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in directory.rglob("*") if path.is_file() and not path.is_symlink()}
        skills[name] = digest([skills[name], files])
    knowledge = {}
    for kb in cap.get("knowledge") or []:
        try:
            data = json.loads(_kb_path(kb).read_text(encoding="utf-8"))
        except FileNotFoundError:
            knowledge[kb] = None
            continue
        knowledge[kb] = {"name": data.get("name"), "documents": [
            {"title": doc["title"], "version": hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()}
            for doc in data.get("docs", [])
        ]}
    value = {"tools": selected_tools, "skills": skills, "knowledge": knowledge, "kb_top_k": cap.get("kb_top_k", 3)}
    return {"revision": digest(value), **value}


def make_manifest(req, resources, revision, model_source, embedding_source, dataset_case, experiment):
    assignment = experiment or {}
    model = {"id": req.model, "source": model_source or {"system": "environment"}}
    expected = dataset_case["case"]["expected"] if dataset_case else None
    if expected is None:
        from task_suite import CASES_BY_TASK

        case = CASES_BY_TASK.get(req.task.strip(), {})
        expected = case.get("expected")
    cap = {key: value for key, value in req.capabilities.items() if key != "knowledge_ticket"}
    return {
        "arena": revision, "grading": GRADE_VERSION, "trace": MEASUREMENT,
        "comparison_track": assignment.get("track", "exploratory"),
        "provider_mode": assignment.get("provider_mode", "live"),
        "task_revision": digest([req.task, req.system_prompt, expected]), "resources": resources,
        "model": model, "embedding": embedding_source, "middlewares": req.middlewares, "capabilities": cap,
        "runtime_state": "isolated" if experiment else "configured",
        "framework_order": list(dict.fromkeys(req.frameworks)),
    }


def paired_schedule(cases, frameworks, repetitions, seed, warmup):
    rng = random.Random(seed)
    orders = {}
    for case in cases:
        order = list(frameworks)
        rng.shuffle(order)
        orders[case] = order
    for repeat in range(-warmup, repetitions):
        case_order = list(cases)
        rng.shuffle(case_order)
        for case in case_order:
            order = orders[case]
            pivot = repeat % len(order)
            yield case, repeat, order[pivot:] + order[:pivot]


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p
    lower = int(index)
    return round(values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (index - lower), 6)


def paired_deltas(blocks):
    """Compare two passing frameworks in the same measured blocks and cohort."""
    groups = defaultdict(list)
    candidates = defaultdict(int)
    for block in blocks:
        experiment = block.get("experiment") or {}
        if not experiment or experiment.get("warmup") or not block.get("comparable", True):
            continue
        rows = sorted(block["results"], key=lambda row: row["framework"])
        for first, second in itertools.combinations(rows, 2):
            one, two = (row.get("execution") or {} for row in (first, second))
            if (one.get("track") != two.get("track") or one.get("resource_mode") != two.get("resource_mode")
                    or one.get("track") in (None, "unverified") or one.get("resource_mode") == "unverified"):
                continue
            if any(one.get(field) != two.get(field) for field in ("retrieval_modes", "generation_profiles")):
                continue
            if experiment.get("track") not in (None, one["track"]):
                continue
            key = (experiment["id"], block["id"], one["track"], one["resource_mode"], first["framework"],
                   second["framework"], one.get("sdk_version"), two.get("sdk_version"),
                   digest([one.get("retrieval_modes"), one.get("generation_profiles")])[:12])
            candidates[key] += 1
            if not all((row.get("evaluation") or {}).get("passed") and row.get("end_to_end_s") is not None
                       for row in (first, second)):
                continue
            groups[key].append(second["end_to_end_s"] - first["end_to_end_s"])
    output = []
    for key in sorted(candidates, key=lambda item: tuple(str(value) for value in item)):
        experiment, case, track, mode, first, second, first_version, second_version, conditions = key
        values = groups[key]
        interval = None
        if len(values) >= 10:
            rng = random.Random(0)
            medians = sorted(median(rng.choices(values, k=len(values))) for _ in range(2000))
            interval = [percentile(medians, 0.025), percentile(medians, 0.975)]
        output.append({"experiment": experiment, "case": case, "track": track, "resource_mode": mode,
                       "conditions": conditions,
                       "first": first, "second": second, "first_version": first_version,
                       "second_version": second_version, "paired_samples": len(values), "eligible_blocks": candidates[key],
                       "median_delta_s": round(median(values), 6) if values else None, "bootstrap_95_s": interval})
    return output
