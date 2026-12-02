# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Inspect one runner's reimbursement trace with a supplied model ID."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNNERS = ROOT / "platform" / "runners"
sys.path.insert(0, str(ROOT / "platform"))
from settings import gateway_config

CFG = {
    "task": "出差住宿一线城市3晚，每晚480元，能否全额报销？用计算器算总额并查知识库报销标准。",
    "system_prompt": "你是严谨的办公助理，回答用中文，简洁。",
    "middlewares": {},
    "capabilities": {
        "native_mount": True,
        "tools": ["calculator"],
        "skills": ["data-analyst"],
        "knowledge": ["company-facts"],
    },
}

SCRIPTS = {
    "dsh": (ROOT / ".venv" / "Scripts" / "python.exe", RUNNERS / "dsh_runner.py"),
    "metagpt": (ROOT / ".venv-meta" / "Scripts" / "python.exe", RUNNERS / "metagpt_runner.py"),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("framework", choices=SCRIPTS)
parser.add_argument("--model-id", required=True)
args = parser.parse_args()
fw = args.framework
py, script = SCRIPTS[fw]
base_url, api_key = gateway_config()
cfg = dict(CFG, framework=fw, model=args.model_id, base_url=base_url, api_key=api_key)
proc = subprocess.run([str(py), str(script)],
                      input=json.dumps(cfg, ensure_ascii=False).encode("utf-8"),
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=400)
out = proc.stdout.decode("utf-8", errors="replace").strip().splitlines()
data = json.loads(out[-1])
print("error:", data.get("error"))
print("elapsed:", data.get("elapsed_s"), "tokens:", data.get("tokens"))
print("answer:", (data.get("answer") or "")[:400])
print("--- trace ---")
for t in data.get("trace") or []:
    if t.get("kind") == "tool":
        print(f"[tool] {t.get('tool')} args={t.get('arguments')} "
              f"result={str(t.get('result'))[:120]} native={t.get('native')}")
    else:
        tc = t.get("tool_calls") or []
        print(f"[llm] tokens={(t.get('tokens') or {}).get('total')} "
              f"tool_calls={[c.get('function', {}).get('name') if isinstance(c, dict) else c for c in tc]}")
if proc.stderr:
    err = proc.stderr.decode("utf-8", errors="replace")[-800:]
    print("--- stderr tail ---\n" + err)
