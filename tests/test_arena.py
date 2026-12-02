# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform"))

import server
import capabilities
import datasets
import knowledge_access
import model_profiles
from evaluation import REIMBURSEMENT_TASK, evaluate
from middleware import (
    ContextWindowMiddleware,
    SyncTracedTransport,
    TracedTransport,
    _record_native_tools,
    build_chain,
    httpx,
    summarize_trace,
)


class ArenaTests(unittest.TestCase):
    @staticmethod
    def add_profile(client, api_key="fixture-secret"):
        return client.post("/api/models", json={"name": "Fixture model", "model": "fixture",
                                               "base_url": "https://fixture.test/v1", "api_key": api_key})

    def test_model_configurations_and_results_are_browser_private(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "RESULTS", Path(tmp)), \
                patch.object(model_profiles, "ROOT", Path(tmp) / "models"), \
                patch.object(server, "run_one", new_callable=AsyncMock,
                             return_value={"framework": "baseline", "answer": "OK"}), \
                patch.dict(os.environ, {"ARENA_GATEWAY_URL": "https://fixture.test/v1", "ARENA_GATEWAY_KEY": "old-secret"}), \
                TestClient(server.app) as owner, TestClient(server.app) as guest:
            self.assertEqual(owner.get("/api/models").json(), [])
            invalid_key = "private-invalid-" + "x" * 4096
            invalid = self.add_profile(owner, invalid_key)
            self.assertEqual(invalid.status_code, 422)
            self.assertNotIn(invalid_key, invalid.text)
            added = self.add_profile(owner)
            self.assertEqual(added.status_code, 201, added.text)
            self.assertIn("HttpOnly", added.headers["set-cookie"])
            self.assertNotIn("fixture-secret", added.text)
            stored = next((Path(tmp) / "models").glob("*/*.json")).read_text(encoding="utf-8")
            self.assertIn("encrypted_key", stored)
            self.assertNotIn("fixture-secret", stored)
            model_id = added.json()["id"]
            self.assertEqual(guest.get("/api/models").json(), [])
            self.assertEqual(guest.post(f"/api/models/{model_id}/test").status_code, 404)
            self.assertEqual(guest.delete(f"/api/models/{model_id}").status_code, 404)
            req = {"model_config_id": model_id, "task": "private task", "frameworks": ["baseline"]}
            self.assertEqual(guest.post("/api/compare", json=req).status_code, 404)
            run = owner.post("/api/compare", json=req)
            self.assertEqual(run.status_code, 200, run.text)
            run_id = run.json()["id"]
            self.assertEqual(run.json()["model"], "fixture")
            self.assertEqual(owner.get(f"/api/history/{run_id}").status_code, 200)
            self.assertEqual(guest.get(f"/api/history/{run_id}").status_code, 404)
            self.assertEqual(guest.get(f"/api/trace/{run_id}/baseline").status_code, 404)
            self.assertEqual(guest.get("/api/history").json(), [])
            self.assertEqual(guest.get("/api/aggregate").json()["total_runs"], 0)
            self.assertEqual(guest.get("/api/traces").json(), [])
            self.assertEqual(owner.delete(f"/api/models/{model_id}").status_code, 200)
            self.assertEqual(owner.get("/api/models").json(), [])

    def test_model_outbound_address_is_pinned_and_private_ips_are_rejected(self):
        profile = {"base_url": "https://provider.example/v1", "api_key": "fixture-secret"}
        resolved = [(2, 1, 6, "", ("93.184.215.14", 443))]
        with patch.object(model_profiles.socket, "getaddrinfo", return_value=resolved), \
                patch.dict(os.environ, {"ARENA_MODEL_TRUSTED_HOSTS": ""}):
            def upstream(request):
                self.assertEqual(request.url.host, "93.184.215.14")
                self.assertEqual(request.headers["Host"], "provider.example")
                self.assertEqual(request.extensions["sni_hostname"], "provider.example")
                return model_profiles.httpx.Response(200, json={"ok": True})

            with model_profiles.httpx.Client(transport=model_profiles.httpx.MockTransport(upstream),
                                             trust_env=False) as client:
                self.assertEqual(model_profiles.post_chat(client, profile, {}).status_code, 200)
            resolved.append((2, 1, 6, "", ("127.0.0.1", 443)))
            with self.assertRaisesRegex(ValueError, "非公网"):
                model_profiles.post_chat(None, profile, {})

    def test_embedding_profiles_keep_model_and_lexical_caches_separate(self):
        calls = []

        def embeddings(_client, profile, texts):
            calls.append((profile["model"], tuple(texts)))
            positive = [1.0, 0.0] if profile["model"] == "one" else [0.0, 1.0]
            negative = positive[::-1]
            data = [{"index": index, "embedding": negative if texts[index].endswith("policy") else positive}
                    for index in reversed(range(len(texts)))]
            return model_profiles.httpx.Response(
                200, json={"data": data},
                request=model_profiles.httpx.Request("POST", "https://fixture.test/v1/embeddings"),
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kb_root = root / "knowledge"
            kb_root.mkdir()
            with patch.object(model_profiles, "ROOT", root / "models"), \
                    patch.object(capabilities, "KB_DIR", kb_root), \
                    patch.object(model_profiles, "post_embeddings", side_effect=embeddings), \
                    TestClient(server.app) as client, TestClient(server.app) as guest:
                kb = client.post("/api/kb", json={"name": "equipment"}).json()["id"]
                for name in ("device", "policy"):
                    client.post(f"/api/kb/{kb}/doc", json={"title": name, "text": f"operational {name}"})
                path = f"/api/kb/{kb}/search"
                one, two = [
                    client.post("/api/models", json={
                        "name": name, "model": name, "kind": "embedding",
                        "base_url": "https://fixture.test/v1/embeddings", "api_key": "embedding-fixture-secret",
                    }).json()
                    for name in ("one", "two")
                ]
                self.assertEqual(one["base_url"], "https://fixture.test/v1")
                self.assertEqual(one["kind"], "embedding")
                self.assertNotIn("embedding-fixture-secret", json.dumps(one))
                self.assertEqual(client.post(f"/api/models/{one['id']}/test").json()["dimensions"], 2)
                self.assertEqual(guest.get(path, params={"q": "semantic", "embedding_config_id": one["id"]}).status_code,
                                 404)
                self.assertEqual(client.post("/api/compare", json={
                    "model_config_id": one["id"], "frameworks": ["baseline"], "task": "test",
                }).status_code, 400)
                self.assertEqual(client.get(path, params={"q": "semantic"}).json()["hits"], [])
                for profile in (one, one, two):
                    result = client.get(path, params={"q": "semantic", "embedding_config_id": profile["id"]}).json()
                    self.assertEqual(result["backend"]["backend"], profile["model"])
                    self.assertEqual({hit["mode"] for hit in result["hits"]}, {"hybrid"})
                    self.assertEqual([hit["doc"] for hit in result["hits"]], ["device"])
                self.assertEqual([
                    name for name, texts in calls if len(texts) == 2
                ], ["one", "two"])
                failed = model_profiles.httpx.Response(
                    401, request=model_profiles.httpx.Request("POST", "https://fixture.test/v1/embeddings")
                )
                with patch.object(model_profiles, "post_embeddings", return_value=failed):
                    result = client.get(path, params={"q": "device", "embedding_config_id": one["id"]}).json()
                    self.assertEqual(result["hits"][0]["mode"], "lexical")
                    self.assertIn("401", result["backend"]["last_error"])

    def test_run_knowledge_ticket_cannot_read_another_library_and_expires(self):
        request = {"query": "test", "kb_id": "mine"}
        path = "/internal/knowledge/search"
        with TestClient(server.app) as client:
            with knowledge_access.lease(["mine"], None) as ticket:
                headers = {"Authorization": "Bearer " + ticket}
                self.assertEqual(client.post(path, json=request, headers=headers).status_code, 200)
                self.assertEqual(client.post(path, json={**request, "kb_id": "other"}, headers=headers).status_code,
                                 400)
            self.assertEqual(client.post(path, json=request, headers=headers).status_code, 404)

    def test_dataset_requires_actual_knowledge_source_in_both_resource_modes(self):
        source = "设备知识库 / 设备借用制度"
        case = {"id": "source", "expected": {"exact": "4", "knowledge_sources": [source]}}
        native = {"answer": "4", "trace": [
            {"kind": "tool", "tool": "mcp__arena__search_knowledge", "result": f"[{source}]\n可借用 4 天"},
        ]}
        egress = {"answer": "4", "trace": [
            {"system_all": [f"# 参考知识（来自共享知识库）\n## [{source}]\n可借用 4 天"]},
        ]}
        self.assertTrue(datasets.grade("demo", case, native, "native")["passed"])
        self.assertTrue(datasets.grade("demo", case, egress, "egress")["passed"])
        self.assertFalse(datasets.grade("demo", case, egress, "native")["passed"])
        self.assertFalse(datasets.grade("demo", case, {"answer": f"4 [{source}]"}, "egress")["resources_verified"])

    def test_uploaded_dataset_passes_one_config_to_multiple_frameworks(self):
        case = {"id": "purchase", "task": "给出采购编号",
                "expected": {"json": {"number": 12}, "tools": ["calculator"]}}
        trace = [{"kind": "tool", "tool": "mcp__arena__calculator", "result": "12"}]
        summary = {"measurement": "gateway-v2", "total_tokens": 11, "llm_calls": 2, "tool_calls": 1}

        async def run(framework, payload, **kwargs):
            self.assertEqual(payload["task"], case["task"])
            self.assertEqual(payload["capabilities"], {"tools": ["calculator"]})
            self.assertNotIn("expected", payload)
            answer = '{"number":12}' if framework == "baseline" else '{"number":true}'
            return {"framework": framework, "answer": answer, "trace": trace,
                    "trace_summary": summary, "elapsed_s": 2}

        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "RESULTS", Path(tmp)), \
                patch.object(datasets, "ROOT", Path(tmp)), patch.object(server, "run_one", side_effect=run), \
                patch.object(model_profiles, "ROOT", Path(tmp) / "models"), \
                TestClient(server.app) as client:
            model_id = self.add_profile(client).json()["id"]
            data = {"name": "采购夹具", "filename": "cases.jsonl", "content": json.dumps(case)}
            upload = client.post("/api/datasets", json=data)
            self.assertEqual(upload.status_code, 201, upload.text)
            self.assertNotIn("expected", upload.text)
            dataset = upload.json()
            self.assertEqual(client.post("/api/datasets", json={
                **data, "content": data["content"] + "\n" + data["content"]
            }).status_code, 400)
            started = client.post(f"/api/datasets/{dataset['id']}/runs", json={
                "frameworks": ["baseline", "agentscope"], "model_config_id": model_id,
                "capabilities": {"tools": ["calculator"]},
            })
            self.assertEqual(started.status_code, 202, started.text)
            batch_id = started.json()["id"]
            for _ in range(100):
                response = client.get(f"/api/dataset-runs/{batch_id}")
                batch = response.json()
                if batch["status"] != "running":
                    break
                time.sleep(.01)
            self.assertEqual(batch["status"], "completed", response.text)
            self.assertEqual(batch["summary"]["baseline"]["passed"], 1)
            self.assertEqual(batch["summary"]["agentscope"]["passed"], 0)
            self.assertEqual(batch["summary"]["baseline"]["metrics"]["tokens"]["samples"], 1)
            result_id = batch["cases"][0]["run_id"]
            record = client.get(f"/api/history/{result_id}").json()
            self.assertEqual(record["dataset"]["batch_id"], batch_id)
            self.assertEqual(record["results"][1]["evaluation"]["resources_verified"], True)
            with TestClient(server.app) as guest:
                self.assertEqual(guest.get("/api/datasets").json(), [])
                self.assertEqual(guest.get(f"/api/dataset-runs/{batch_id}").status_code, 404)

    def test_resource_uploads_are_visible_in_catalog_and_retrieval(self):
        markdown = "---\nname: test-skill\ndescription: >\n  多行描述\n  可以正常加载\n---\n测试正文\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skills = root / "skills"
            knowledge = root / "kb"
            skills.mkdir()
            knowledge.mkdir()
            with patch.object(capabilities, "SKILLS_DIR", skills), patch.object(capabilities, "KB_DIR", knowledge), \
                    TestClient(server.app) as client:
                result = client.post("/api/skills", json={"markdown": markdown})
                self.assertEqual(result.status_code, 201, result.text)
                self.assertEqual(client.post("/api/skills", json={"markdown": markdown}).status_code, 409)
                self.assertIn("测试正文", capabilities.execute_tool("load_skill", {"name": "test-skill"}))
                kb = client.post("/api/kb", json={"name": "知识库夹具"}).json()["id"]
                result = client.post(f"/api/kb/{kb}/doc", json={"title": "入职", "text": "员工入职办理联系人为办公室。"})
                self.assertEqual(result.status_code, 200, result.text)
                hits = client.get(f"/api/kb/{kb}/search", params={"q": "员工入职"}).json()["hits"]
                self.assertEqual([entry["doc"] for entry in hits], ["入职"])
                self.assertIn("test-skill", {item["name"] for item in client.get("/api/capabilities").json()["skills"]})

    def test_mechanism_tags_are_exposed_for_frameworks_and_old_workflow_results(self):
        results = [{"framework": "maf_workflow", "answer": "fixture"},
                   {"framework": "maf_magentic", "answer": "fixture"}]
        record = {"id": "legacy", "ts": "2026-11-23 10:00:00", "task": "fixture",
                  "model": "fixture", "results": results}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(server, "RESULTS", Path(tmp)),
            TestClient(server.app) as client,
        ):
            path = Path(tmp) / "legacy.json"
            original = json.dumps(record)
            path.write_text(original, encoding="utf-8")
            frameworks = client.get("/api/frameworks").json()
            self.assertEqual({row["id"] for row in frameworks}, set(server.FRAMEWORKS))
            self.assertTrue(all(row["mechanism_tags"] for row in frameworks))
            expected = {"maf_workflow": ["固定并行图编排"], "maf_magentic": ["动态规划执行", "多 Agent 委派"]}
            history = client.get("/api/history/legacy").json()
            self.assertEqual({x["framework"]: x["mechanism_tags"] for x in history["results"]}, expected)
            aggregate = client.get("/api/aggregate").json()
            self.assertEqual({x["id"]: x["mechanism_tags"] for x in aggregate["frameworks"]}, expected)
            traces = client.get("/api/traces").json()
            self.assertEqual({x["framework"]: x["mechanism_tags"] for x in traces}, expected)
            for framework in expected:
                detail = client.get(f"/api/trace/legacy/{framework}").json()
                self.assertEqual(detail["mechanism_tags"], expected[framework])
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_native_tool_results_match_their_parallel_branch(self):
        trace = [
            {"framework": "calc", "tool_calls": [{"id": "calc-1", "function": {"name": "calculator"}}]},
            {"framework": "policy", "tool_calls": [{"id": "kb-1", "function": {"name": "search_knowledge"}}]},
        ]
        _record_native_tools(trace, [{"role": "tool", "tool_call_id": "calc-1", "content": "1440"}], "calc")
        _record_native_tools(trace, [{"role": "tool", "tool_call_id": "kb-1", "content": "500元"}], "policy")
        self.assertEqual([(entry["framework"], entry["result"]) for entry in trace if entry.get("kind") == "tool"],
                         [("calc", "1440"), ("policy", "500元")])

    def test_tool_rounds_and_retries_are_counted_for_both_transports(self):
        capabilities = {"tools": ["calculator"]}
        for sync in (False, True):
            with self.subTest(sync=sync):
                payloads = []
                trace = []

                def gateway(request):
                    payloads.append(json.loads(request.content))
                    if len(payloads) == 1:
                        return httpx.Response(429, json={"error": {"message": "limited"}})
                    message = {"role": "assistant", "content": "1440"}
                    if len(payloads) == 2:
                        message["content"] = None
                        message["tool_calls"] = [{
                            "id": "calc", "type": "function",
                            "function": {"name": "calculator", "arguments": '{"expression":"3*480"}'},
                        }]
                    return httpx.Response(200, json={
                        "model": "fixture",
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    })

                args = (build_chain({}, capabilities), trace, "baseline")
                options = {"inner": httpx.MockTransport(gateway), "tool_loop": True}
                body = {"model": "fixture", "stream": True,
                        "messages": [{"role": "user", "content": "3*480?"}]}
                url = "http://fixture/v1/chat/completions"

                async def post_async():
                    async with httpx.AsyncClient(transport=TracedTransport(*args, **options)) as client:
                        return await client.post(url, json=body)

                with patch("asyncio.sleep", new_callable=AsyncMock):
                    if sync:
                        with httpx.Client(transport=SyncTracedTransport(*args, **options)) as client:
                            response = client.post(url, json=body)
                    else:
                        response = asyncio.run(post_async())

                summary = summarize_trace(trace)
                self.assertEqual(response.headers["content-type"], "text/event-stream")
                self.assertTrue(all(payload["stream"] is False for payload in payloads))
                self.assertEqual(payloads[-1]["messages"][-1]["content"], "1440")
                self.assertEqual(summary["llm_calls"], 2)
                self.assertEqual(summary["gateway_attempts"], 3)
                self.assertEqual(summary["total_tokens"], 30)
                self.assertEqual(summary["tool_calls"], 1)

    def test_context_cut_keeps_a_complete_tool_group(self):
        messages = [
            {"role": "developer", "content": "rule"},
            {"role": "user", "content": "request"},
            {"role": "assistant", "tool_calls": [{"id": "one"}, {"id": "two"}]},
            {"role": "tool", "tool_call_id": "one", "content": "a"},
            {"role": "tool", "tool_call_id": "two", "content": "b"},
        ]
        ctx = {"payload": {"messages": messages}}
        asyncio.run(ContextWindowMiddleware({"keep": 2, "summarize": False}).on_model_call(ctx, AsyncMock()))
        self.assertEqual(ctx["payload"]["messages"], [messages[0], *messages[2:]])

    def test_batch_keeps_results_and_persists_configuration(self):
        answer = {"framework": "baseline", "answer": "每晚500元上限，可全额报销1440元。",
                  "trace_summary": {"measurement": "gateway-v2", "total_tokens": 30}}
        async def runner(framework, payload, **_):
            self.assertNotEqual(payload["api_key"], "fixture-secret")
            if framework == "baseline":
                return answer
            raise FileNotFoundError(payload["api_key"])

        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "RESULTS", Path(tmp)), \
                patch.object(server, "run_one", side_effect=runner), \
                patch.object(model_profiles, "ROOT", Path(tmp) / "models"), TestClient(server.app) as client:
            model_id = self.add_profile(client).json()["id"]
            response = client.post("/api/compare", json={
                "task": REIMBURSEMENT_TASK, "frameworks": ["baseline", "agentscope"],
                "model_config_id": model_id,
                "system_prompt": "fixture prompt", "capabilities": {"native_mount": True, "tools": ["calculator"]},
            })
            self.assertEqual(response.status_code, 200, response.text)
            record = response.json()
            self.assertEqual(record["system_prompt"], "fixture prompt")
            self.assertEqual([r["resource_mode"] for r in record["results"]], ["egress", "native"])
            self.assertEqual(record["results"][0]["mechanism_tags"], ["中央工具循环"])
            self.assertTrue(record["results"][0]["evaluation"]["answer_correct"])
            self.assertNotIn("fixture-secret", response.text)
            self.assertIn("[redacted]", record["results"][1]["error"])
            current = client.get("/api/aggregate", params={"measurement": "gateway-v2"}).json()
            self.assertEqual({row["id"]: row["success"] for row in current["frameworks"]},
                             {"baseline": 1, "agentscope": 0})
            filtered = client.get("/api/aggregate", params={
                "config_id": record["config_id"], "resource_mode": "egress", "case": "reimbursement-v1",
            }).json()
            self.assertEqual([(f["id"], f["success"]) for f in filtered["frameworks"]], [("baseline", 1)])
            old = {"id": "legacy", "ts": record["ts"], "task": REIMBURSEMENT_TASK, "model": record["model"],
                   "results": [{"framework": "baseline", "answer": "示例答案", "tokens": 15}]}
            (Path(tmp) / "legacy.json").write_text(json.dumps(old), encoding="utf-8")
            mixed = client.get("/api/aggregate").json()
            self.assertTrue(mixed["mixed_measurement"])
            self.assertTrue(all(row["avg_tokens"] is None for row in mixed["frameworks"]))

    def test_reimbursement_requires_correct_amount_and_positive_conclusion(self):
        for answer in ("", "1440元，标准500元，不可以全额报销。", "1440.01元，标准500元，可以全额报销。"):
            with self.subTest(answer=answer):
                result = evaluate(REIMBURSEMENT_TASK, {"answer": answer}, "native")
                self.assertFalse(result["answer_correct"])
                self.assertIsNone(result["resources_verified"])

    def test_suite_scores_answer_and_tool_evidence_independently(self):
        from task_suite import CASES

        case = CASES["chain"]
        result = {"answer": json.dumps(case["expected"]), "trace": [{"model": "fixture"}]}
        score = evaluate(case["task"], result, "native")
        self.assertTrue(score["answer_correct"])
        self.assertFalse(score["resources_verified"])
        result["trace"].extend([
            {"kind": "tool", "tool": "mcp__arena__unit_convert", "result": "3750 m"},
            {"kind": "tool", "tool": "unit_convert", "result": "190 m"},
            {"kind": "tool", "tool": "calculator", "result": "255"},
        ])
        self.assertTrue(evaluate(case["task"], result, "native")["resources_verified"])
        wrong = dict(case["expected"], shortage_m=64)
        result["answer"] = json.dumps(wrong)
        self.assertFalse(evaluate(case["task"], result, "native")["answer_correct"])


if __name__ == "__main__":
    unittest.main()
