# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Shared capability layer: tools, skills, knowledge bases.

Design references AgentScope 2.x:
- tools  -> agentscope.tool.Toolkit (shared registry + OpenAI schema)
- skills -> agentscope.skill.Skill (name/description/markdown, progressive
            disclosure: only name+description go into the prompt; full
            markdown is fetched on demand via the load_skill tool)
- knowledge -> agentscope RAGMiddleware static mode (retrieve then inject)

Everything here is framework-agnostic: capabilities are delivered either
through the middleware layer (prompt injection / tools schema injection)
or executed centrally in the transport tool loop, so all frameworks share
the exact same capability implementations.
"""
import datetime
import hashlib
import json
import math
import re
from pathlib import Path
from threading import RLock

from resource_files import write_json, write_text

ROOT = Path(__file__).resolve().parent
SKILLS_DIR = ROOT / "skills"
KB_DIR = ROOT / "knowledge"
SKILLS_DIR.mkdir(exist_ok=True)
KB_DIR.mkdir(exist_ok=True)
_kb_lock = RLock()
_skill_lock = RLock()


# ---------------------------------------------------------------- tools

def _calculator(expression: str) -> str:
    """Safe arithmetic evaluator (+ - * / ** % parentheses, math funcs)."""
    allowed = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sqrt": math.sqrt, "pow": pow, "pi": math.pi, "e": math.e,
        "log": math.log, "log10": math.log10, "sin": math.sin,
        "cos": math.cos, "tan": math.tan,
    }
    expr = expression.strip()
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/%()., \t]+", expr):
        return "error: expression contains disallowed characters"
    try:
        val = eval(expr, {"__builtins__": {}}, allowed)  # noqa: S307
        return str(val)
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def _current_time(timezone_offset_hours: float = 8) -> str:
    tz = datetime.timezone(datetime.timedelta(hours=timezone_offset_hours))
    return datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %A")


def _load_skill(name: str) -> str:
    for s in list_skills():
        if s["name"] == name:
            return s["markdown"]
    return f"error: skill '{name}' not found. available: " + ", ".join(
        s["name"] for s in list_skills()
    )


def _search_knowledge(query: str, kb: str = "", top_k: int = 3, *, kb_ids=None,
                      knowledge_ticket=None, evidence=None) -> str:
    hits, note = _knowledge_hits(query, kb or None, int(top_k), kb_ids, knowledge_ticket)
    if evidence is not None:
        evidence.extend(knowledge_sources(hits))
    if not hits:
        return note + "no relevant knowledge found"
    return note + "\n\n".join(
        f"[{h['kb_name']} / {h['doc']}]\n{h['chunk']}" for h in hits
    )


TOOL_REGISTRY = {
    "calculator": {
        "fn": _calculator,
        "description": "计算数学表达式，支持 + - * / ** % 括号及 sqrt/log/sin 等函数",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "如 (3+5)*2 或 sqrt(144)"}},
            "required": ["expression"],
        },
    },
    "current_time": {
        "fn": _current_time,
        "description": "获取当前日期时间（默认东八区），含星期",
        "parameters": {
            "type": "object",
            "properties": {"timezone_offset_hours": {"type": "number", "description": "时区偏移小时，默认8"}},
            "required": [],
        },
    },
    "load_skill": {
        "fn": _load_skill,
        "description": "按名称加载技能(skill)的完整操作指南 markdown",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "技能名称"}},
            "required": ["name"],
        },
    },
    "search_knowledge": {
        "fn": _search_knowledge,
        "description": "在知识库中检索与查询相关的文档片段",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索查询"},
                "kb": {"type": "string", "description": "知识库 id，留空搜全部"},
                "top_k": {"type": "integer", "description": "返回条数，默认3"},
            },
            "required": ["query"],
        },
    },
}


# ------------------------------------------------- dynamic custom tools
# Drop a .py file into platform/custom_tools/ and it is auto-discovered.
# Convention: the module defines TOOL = {"description": str,
# "parameters": <JSON schema>, "fn": callable}. No adapter code anywhere:
# the MCP server, the export-injection middleware and the central tool
# loop all read the live registry, so a new tool reaches every framework
# automatically (next run / next MCP list_tools).
CUSTOM_TOOLS_DIR = ROOT / "custom_tools"
CUSTOM_TOOLS_DIR.mkdir(exist_ok=True)
_custom_loaded = {}


def _load_custom_tools():
    import importlib.util

    for path in sorted(CUSTOM_TOOLS_DIR.glob("*.py")):
        key = (path.name, path.stat().st_mtime_ns)
        if _custom_loaded.get(path.name) == key:
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                f"custom_tool_{path.stem}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            tool = getattr(mod, "TOOL", None)
            if tool and all(k in tool for k in ("description", "parameters", "fn")):
                TOOL_REGISTRY[path.stem] = tool
                _custom_loaded[path.name] = key
        except Exception:  # noqa: BLE001
            continue


def refresh_registry():
    """Pick up newly added/edited custom tool files (called per request)."""
    from external_mcp import list_servers

    _load_custom_tools()
    remote = {tool["name"]: tool for server in list_servers() for tool in server["tools"]}
    return TOOL_REGISTRY | remote


_load_custom_tools()


def tool_schemas(names):
    registry = refresh_registry()
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": registry[n]["description"],
                "parameters": registry[n]["parameters"],
            },
        }
        for n in names if n in registry
    ]


def execute_tool(name, arguments):
    from external_mcp import TOOL_ID, call_bridge

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return f"error: invalid JSON arguments: {arguments[:200]}"
    if arguments is not None and not isinstance(arguments, dict):
        return "error: tool arguments must be an object"
    if TOOL_ID.fullmatch(name or ""):
        return call_bridge(name, arguments or {})
    spec = TOOL_REGISTRY.get(name)
    if spec is None:
        return f"error: unknown tool '{name}'"
    try:
        return str(spec["fn"](**(arguments or {})))
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}: {e}"


# ---------------------------------------------------------------- skills

def list_skills():
    """SKILL.md convention (same as AgentScope LocalSkillLoader): each
    subdirectory holds a SKILL.md with optional YAML-ish front matter."""
    out = []
    for d in sorted(SKILLS_DIR.iterdir()):
        f = d / "SKILL.md"
        if not f.is_file():
            continue
        text = f.read_text(encoding="utf-8-sig")
        name, desc = d.name, ""
        m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
        body = text
        if m:
            for line in m.group(1).splitlines():
                if line.startswith("name:"):
                    name = line.split(":", 1)[1].strip()
                elif line.startswith("description:"):
                    desc = line.split(":", 1)[1].strip()
            body = text[m.end():]
        if not desc:
            desc = next((l.strip("# ").strip() for l in body.splitlines() if l.strip()), "")
        out.append({"name": name, "description": desc, "markdown": body,
                    "chars": len(body)})
    return out


def install_skill(markdown):
    markdown = markdown.lstrip("\ufeff").replace("\r\n", "\n")
    front = re.match(r"^---[^\S\n]*\n(.*?)\n---[^\S\n]*(?:\n|$)", markdown, re.DOTALL)
    if not front or not markdown[front.end():].strip():
        raise ValueError("SKILL.md 需要 YAML 头部和正文")
    # YAML safely handles quoted and multiline descriptions in published skills.
    import yaml

    try:
        meta = yaml.safe_load(front[1])
    except yaml.YAMLError as exc:
        raise ValueError("SKILL.md 的 YAML 头部格式有误") from exc
    name = meta.get("name") if isinstance(meta, dict) else None
    desc = meta.get("description") if isinstance(meta, dict) else None
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or len(name) > 64:
        raise ValueError("Skill 名称需为 1–64 字符，由小写字母、数字和连字符组成")
    if not isinstance(desc, str) or not desc.strip() or len(desc) > 1024:
        raise ValueError("Skill 需要 1–1024 字符的 description")
    with _skill_lock:
        target = SKILLS_DIR / name / "SKILL.md"
        if target.exists() or name in {skill["name"] for skill in list_skills()}:
            raise FileExistsError("同名 Skill 已安装")
        # Normalize the header used by older runner-side skill readers.
        normalized = " ".join(desc.split())
        write_text(target, f"---\nname: {name}\ndescription: {normalized}\n---\n"
                   + markdown[front.end():])
    return {"name": name, "description": normalized}


def skills_prompt(names):
    """Progressive disclosure: only name + description in the prompt."""
    chosen = [s for s in list_skills() if not names or s["name"] in names]
    if not chosen:
        return ""
    lines = ["# 可用技能（Skills）", "需要时用 load_skill 工具加载完整指南后照做："]
    for s in chosen:
        lines.append(f"- {s['name']}: {s['description']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- knowledge

def _kb_path(kb_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", kb_id):
        raise ValueError("kb not found")
    return KB_DIR / f"{kb_id}.json"


def list_kbs():
    out = []
    for p in sorted(KB_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({"id": d["id"], "name": d["name"],
                        "docs": len(d.get("docs", [])),
                        "chars": sum(len(x["text"]) for x in d.get("docs", []))})
        except Exception:  # noqa: BLE001
            continue
    return out


def create_kb(name):
    kb_id = re.sub(r"[^a-zA-Z0-9_-]", "", name.lower().replace(" ", "-")) or "kb"
    base, i = kb_id, 1
    with _kb_lock:
        while _kb_path(kb_id).exists():
            i += 1
            kb_id = f"{base}-{i}"
        write_json(_kb_path(kb_id), {"id": kb_id, "name": name, "docs": []})
    return kb_id


def delete_kb(kb_id):
    try:
        p = _kb_path(kb_id)
    except ValueError:
        return False
    with _kb_lock:
        try:
            p.unlink()
        except FileNotFoundError:
            return False
        return True


def add_doc(kb_id, title, text):
    p = _kb_path(kb_id)
    with _kb_lock:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError("kb not found") from exc
        d["docs"].append({"title": title, "text": text})
        write_json(p, d)
        return len(d["docs"])


def _chunks(text, size=400):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    parts = (para[i:i + size] for para in paras for i in range(0, len(para), size))
    for para in parts:
        if len(buf) + len(para) > size and buf:
            chunks.append(buf)
            buf = para
        else:
            buf = (buf + "\n" + para) if buf else para
    if buf:
        chunks.append(buf)
    return chunks or [text[:size]]


def _score(query, chunk):
    """CJK-aware keyword overlap score (lexical fallback)."""
    q = query.lower()
    terms = re.findall(r"[a-z0-9]+", q)
    cjk = re.findall(r"[\u4e00-\u9fff]", q)
    grams = set(terms)
    for i in range(len(cjk) - 1):
        grams.add(cjk[i] + cjk[i + 1])
    grams.update(cjk)
    c = chunk.lower()
    if not grams:
        return 0.0
    hit = sum(1 for g in grams if g in c)
    return hit / len(grams)


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        return 0.0
    return dot / (na * nb)


def _chunk_key(chunk):
    import hashlib
    return hashlib.md5(chunk.encode("utf-8")).hexdigest()


def _ensure_vectors(d, path, embed, cache_id, dimensions):
    """Return cached vectors when all chunks use the query's embedding space."""
    from embedder import valid_vector

    chunks = {}
    for doc in d.get("docs", []):
        for ch in _chunks(doc["text"]):
            chunks[_chunk_key(ch)] = ch
    # Derived data has its own content-addressed file, so retrieval cannot
    # overwrite source documents being edited by the web process.
    content = f"{path.stem}:" + ",".join(sorted(chunks))
    cache_key = _chunk_key(f"{cache_id}:{dimensions}:{content}")
    cache_path = path.parent / ".vectors" / f"{cache_key}.json"
    cache = {}
    try:
        cache.update(json.loads(cache_path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        pass
    cache = {key: vector for key, vector in cache.items()
             if key in chunks and valid_vector(vector, dimensions)}
    missing = [(key, chunk) for key, chunk in chunks.items() if key not in cache]
    before = len(cache)
    if missing:
        # batch in groups of 32 to respect API limits
        for i in range(0, len(missing), 32):
            batch = missing[i:i + 32]
            vecs = embed([ch for _, ch in batch])
            if not vecs or len(vecs) != len(batch) or not all(valid_vector(v, dimensions) for v in vecs):
                break
            for (k, _), v in zip(batch, vecs):
                cache[k] = v
        if len(cache) > before:
            write_json(cache_path, cache)
    return cache if chunks.keys() <= cache.keys() else {}


def search_kb(query, kb_id=None, top_k=3, *, kb_ids=None, embedding=None, cache_id=None):
    """Rank chunks using lexical overlap, or a blend with vector cosine."""
    from embedder import valid_vector

    if kb_id:
        if kb_ids is not None and kb_id not in kb_ids:
            raise ValueError("kb not selected")
        files = [_kb_path(kb_id)]
    elif kb_ids is not None:
        files = [_kb_path(key) for key in dict.fromkeys(kb_ids)]
    else:
        files = sorted(KB_DIR.glob("*.json"))
    kbs = []
    for p in files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        if d.get("docs"):
            kbs.append((d, p))

    qvec = None
    if kbs and embedding is not None:
        qv = embedding([query])
        if qv and valid_vector(qv[0]):
            qvec = qv[0]

    hits = []
    for d, path in kbs:
        cache = _ensure_vectors(d, path, embedding, cache_id, len(qvec)) if qvec is not None else {}
        for doc in d.get("docs", []):
            version = hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()
            for ch in _chunks(doc["text"]):
                lex = _score(query, ch)
                cos = None
                if cache:
                    v = cache.get(_chunk_key(ch))
                    if v:
                        cos = _cosine(qvec, v)
                if cos is not None:
                    s = 0.7 * cos + 0.3 * lex
                    mode = "hybrid"
                    threshold = 0.35
                else:
                    s = lex
                    mode = "lexical"
                    threshold = 0.1
                if s > threshold:
                    hits.append({"score": round(s, 3), "mode": mode,
                                 "kb_id": path.stem,
                                 "document_version": version,
                                 "kb_name": d["name"], "doc": doc["title"],
                                 "chunk": ch})
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:top_k]


def _knowledge_hits(query, kb_id, top_k, kb_ids, ticket):
    if ticket:
        from knowledge_access import remote_search

        data = remote_search(ticket, query, kb_id, top_k)
        note = "向量检索不可用，部分或全部结果使用词法匹配。\n" if data["backend"]["last_error"] else ""
        return data["hits"], note
    return search_kb(query, kb_id=kb_id, top_k=top_k, kb_ids=kb_ids), ""


def knowledge_sources(hits):
    return [{key: hit[key] for key in ("kb_id", "kb_name", "doc", "document_version", "mode") if key in hit}
            for hit in hits]


def knowledge_prompt(query, kb_ids, top_k=3, *, knowledge_ticket=None, evidence=None):
    """Static RAG mode: retrieve for the task, inject into system prompt."""
    hits, note = _knowledge_hits(query, None, top_k, kb_ids or [], knowledge_ticket)
    if evidence is not None:
        evidence.extend(knowledge_sources(hits))
    if not hits:
        return ""
    lines = ["# 参考知识（来自共享知识库，回答时优先依据这些内容）"]
    if note:
        lines.append(note.rstrip())
    for h in hits:
        lines.append(f"## [{h['kb_name']} / {h['doc']}]\n{h['chunk']}")
    return "\n\n".join(lines)
