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
import trace_timing
from evaluation import REIMBURSEMENT_TASK, evaluate
from middleware import (
    ContextWindowMiddleware,
    SyncTracedTransport,
    TracedTransport,
    _record_native_tools,
    build_chain,
    httpx,
    sse_response,
    summarize_trace,
)
from runners import dsh_runner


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
        documents = [{"kb_id": "equipment", "kb_name": "设备知识库", "doc": "设备借用制度",
                      "document_version": "fixture"}]
        native = {"answer": "4", "trace": [
            {"kind": "tool", "tool": "mcp__arena__search_knowledge", "execution_id": "one", "tool_ok": True,
             "timing_source": "mcp", "knowledge_sources": documents},
        ]}
        egress = {"answer": "4", "trace": [
            {"kind": "model"}, {"kind": "context", "name": "knowledge_prefetch", "context_found": True,
                                "timing_source": "prefetch", "knowledge_sources": documents},
        ]}
        self.assertTrue(datasets.grade("demo", case, native, "native")["passed"])
        self.assertTrue(datasets.grade("demo", case, egress, "egress")["passed"])
        self.assertFalse(datasets.grade("demo", case, egress, "native")["passed"])
        self.assertFalse(datasets.grade("demo", case, {"answer": f"4 [{source}]"}, "egress")["resources_verified"])

    def test_uploaded_dataset_passes_one_config_to_multiple_frameworks(self):
        case = {"id": "purchase", "task": "给出采购编号",
                "expected": {"json": {"number": 12}, "tools": ["calculator"]}}
        trace = [{"kind": "tool", "tool": "mcp__arena__calculator", "result": "12",
                  "execution_id": "actual", "tool_ok": True, "timing_source": "central"}]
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

    def test_observed_tools_require_matching_results_and_are_not_timed(self):
        trace = [{"seq": 1, "framework": "fixture", "tool_calls": [
            {"id": "a", "function": {"name": "one"}},
            {"id": "b", "function": {"name": "two"}},
        ]}]
        _record_native_tools(trace, [{"role": "user", "content": "not a tool result"}], "fixture")
        self.assertEqual(len(trace), 1)
        for tool_id in ("b", "a", "a"):
            _record_native_tools(trace, [{"role": "tool", "tool_call_id": tool_id, "content": tool_id}], "fixture")
        self.assertEqual([step["call_id"] for step in trace[1:]], ["b", "a"])
        self.assertTrue(all(step["elapsed_s"] is None for step in trace[1:]))

    def test_mcp_trace_keeps_real_parallel_offsets_without_double_counting(self):
        def call(call_id, seconds):
            return {"id": call_id, "function": {"name": "pause", "arguments": json.dumps({"seconds":seconds})}}

        trace = [{"seq": 1, "framework": "fixture", "tool_calls": [call("a", 1), call("b", 2)],
                  **trace_timing.timing(100, 101, "gateway")}]
        _record_native_tools(trace, [
            {"role": "tool", "tool_call_id": "b", "content": "second"},
            {"role": "tool", "tool_call_id": "a", "content": "first"},
        ], "fixture")
        with tempfile.TemporaryDirectory() as tmp, patch.object(trace_timing, "CAPTURE_DIR", Path(tmp)):
            with trace_timing.capture_native({"capabilities":{"native_mount":True}}) as (cfg, capture):
                capture_id = cfg["trace_capture"]
                trace_timing.record_mcp(capture_id, "pause", {"seconds":1}, "first", 101.2, 102.2)
                trace_timing.record_mcp(capture_id, "pause", {"seconds":2}, "second", 101.4, 101.75)
                final = trace_timing.finish_trace(trace, 100, capture)
            self.assertFalse(capture.exists())
        self.assertEqual([(s["result"], s["start_s"], s["end_s"]) for s in final[1:]],
                         [("first", 1.2, 2.2), ("second", 1.4, 1.75)])
        self.assertEqual(summarize_trace(final)["tool_calls"], 2)
        self.assertEqual([s["parent_seq"] for s in final[1:]], [1, 1])

    def test_mcp_tool_links_framework_result_when_mcp_provides_defaults(self):
        requested = {"query": "policy"}
        trace = [{"seq": 1, "framework": "smolagents", "tool_calls": [
                  {"id": "search", "function": {"name": "search_knowledge", "arguments": requested}}],
                  **trace_timing.timing(100, 101, "gateway")}]
        trace.append({"kind": "tool", "tool": "search_knowledge", "call_id": "search", "parent_seq": 1,
                      "timing_source": "observed", "_observed_at": 103,
                      "_argument_key": trace_timing.argument_key(requested), "_arguments_with_defaults_omitted": requested})
        with tempfile.TemporaryDirectory() as tmp, patch.object(trace_timing, "CAPTURE_DIR", Path(tmp)):
            with trace_timing.capture_native({"capabilities":{"native_mount":True}}) as (cfg, capture):
                trace_timing.record_mcp(cfg["trace_capture"], "search_knowledge", {"query":"policy", "kb":""},
                                        "500", 101.2, 102.1)
                final = trace_timing.finish_trace(trace, 100, capture)
        self.assertEqual([(entry["tool"], entry["call_id"], entry["parent_seq"], entry["timing_source"])
                          for entry in final[1:]], [("search_knowledge", "search", 1, "mcp")])
        self.assertNotIn("_arguments", final[1])

    def test_mcp_scope_rejection_does_not_count_as_execution(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trace_timing, "CAPTURE_DIR", Path(tmp)):
            with trace_timing.capture_native({"capabilities": {"native_mount": True}}) as (cfg, capture):
                trace_timing.record_mcp(cfg["trace_capture"], "load_skill", {"name": "data-analyst"},
                                        "error: skill not selected", 10.1, 10.2, skip_reason="outside_scope")
                summary = summarize_trace(trace_timing.finish_trace([], 10, capture))
                self.assertEqual((summary["tool_calls"], summary["verified_tool_calls"], summary["tool_skipped"]),
                                 (0, 0, 1))

    def test_dsh_sdk_uses_linked_session_timestamps(self):
        session = [
            {"type":"tool/call", "seq":8, "time":1100, "data":{"callId":"skill-call"}},
            {"type":"tool/result", "surfaceOp":"append", "time":1132, "sourceEventSeqs":[8],
             "data":{"message":{"toolCallId":"skill-call"}}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            (home / "sessions" / "test.jsonl").write_text("\n".join(map(json.dumps, session)), encoding="utf8")
            _, spans = dsh_runner._read_session_metrics(home)
        trace = [{"seq":1, "framework":"dsh", "tool_calls":[{"id":"skill-call", "function":{"name":"skill"}}],
                  **trace_timing.timing(100, 100.09, "gateway")}]
        events = [{"type":"tool_call","callId":"skill-call","tool":"skill","input":{"name":"test"}},
                  {"type":"tool_result","callId":"skill-call","status":"completed","result":"content"}]
        sdk = dsh_runner._events_to_trace(events, trace, "dsh", spans, (1000, 100), 101)
        actual = trace_timing.finish_trace(sdk, 100)[1]
        self.assertEqual((actual["timing_basis"], actual["parent_seq"], actual["start_s"], actual["end_s"]),
                         ("dsh-session", 1, .1, .132))

    def test_llm_occupied_time_counts_overlapping_requests_once(self):
        trace = [{"start_s": 0, "end_s": 2, "elapsed_s": 2}, {"start_s": 1, "end_s": 3, "elapsed_s": 2}]
        summary = summarize_trace(trace)
        self.assertEqual(summary["llm_time_s"], 4)
        self.assertEqual(summary["llm_active_s"], 3)
        record = {"id": "r", "ts": "", "task": "fixture", "model": "fixture"}
        result = {"answer": "fixture", "elapsed_s": 5, "framework": "baseline", "trace_summary": summary, "trace": trace}
        self.assertEqual(server._sample(record, result)["overhead_s"], 2)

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
                            "id": "unknown", "type": "function",
                            "function": {"name": "missing_tool", "arguments": "{}"},
                        }, {
                            "id": "calc", "type": "function",
                            "function": {"name": "calculator", "arguments": '{"expression":"3*480"}'},
                        }]
                    return httpx.Response(200, json={
                        "model": "fixture",
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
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
                self.assertEqual(summary["tool_requests"], 2)
                self.assertEqual(summary["tool_skipped"], 1)
                self.assertEqual(summary["tool_observations"], 0)
                self.assertEqual(summary["gateway_failures"], 1)
                self.assertEqual(summary["gateway_retries"], 1)
                self.assertEqual(trace[0]["request_id"], trace[1]["request_id"])
                self.assertNotEqual(trace[1]["request_id"], trace[-1]["request_id"])
                self.assertEqual(trace[2]["parent_seq"], trace[1]["seq"])
                self.assertEqual(trace[2]["skip_reason"], "not_exposed")
                self.assertTrue(all(entry["sdk_stream_requested"] for entry in (trace[0], trace[1], trace[-1])))

    def test_disabled_trace_keeps_tool_execution_without_recording_it(self):
        messages = []

        def gateway(request):
            messages.append(json.loads(request.content)["messages"])
            if len(messages) == 1:
                message = {"role": "assistant", "tool_calls": [{"id": "calc", "type": "function", "function": {
                    "name": "calculator", "arguments": '{"expression":"7*6"}',
                }}]}
            else:
                message = {"role": "assistant", "content": "42"}
            return httpx.Response(200, json={"choices": [{"message": message}]})

        trace = []
        chain = build_chain({"tracing": False}, {"tools": ["calculator"]})
        transport = SyncTracedTransport(chain, trace, "baseline", inner=httpx.MockTransport(gateway), tool_loop=True)
        with httpx.Client(transport=transport) as client:
            client.post("http://fixture/v1/chat/completions", json={"messages": [{"role": "user", "content": "7*6"}]})
        self.assertEqual(messages[1][-1]["content"], "42")
        self.assertEqual(trace, [])
        self.assertIsNone(summarize_trace(trace, enabled=False)["tool_calls"])

    def test_sse_replays_each_parallel_tool_in_its_own_event(self):
        calls = [{"id": key, "type": "function", "function": {"name": name, "arguments": "{}"}}
                 for key, name in (("one", "calculator"), ("two", "search_knowledge"))]
        usage = {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42}
        stream = sse_response(httpx.Response(200, json={"choices": [
            {"message": {"role": "assistant", "tool_calls": calls}, "finish_reason": "tool_calls"}], "usage": usage}))
        events = [json.loads(line[6:]) for line in stream.decode().splitlines()
                  if line.startswith("data: {")]
        deltas = [event["choices"][0]["delta"]["tool_calls"][0] for event in events
                  if event["choices"][0]["delta"].get("tool_calls")]
        self.assertEqual(deltas, [call | {"index": index} for index, call in enumerate(calls)])
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(events[-1]["usage"], usage)

    def test_history_and_dashboard_use_the_same_trace_counts(self):
        steps = [
            {"kind": "model", "seq": 1, "gateway_attempt": 1, "tokens": {"total": 6}, "status": 200,
             "tool_calls": [{"id": "a"}, {"id": "b"}], "start_s": 0, "end_s": 1, "elapsed_s": 1},
            {"kind": "tool", "seq": 2, "tool": "measured", "timing_source": "mcp", "tool_ok": False},
            {"kind": "tool", "seq": 3, "tool": "observed", "timing_source": "observed"},
            {"kind": "context", "seq": 4, "timing_source": "prefetch"},
            {"kind": "model", "seq": 5, "gateway_attempt": 1, "status": 200,
             "start_s": 2, "end_s": 3, "elapsed_s": 1},
        ]
        record = {"id": "trace-audit", "ts": "2026-01-01 01:00:00", "model": "demo", "task": "fixture",
                  "measurement": trace_timing.MEASUREMENT, "results": [{"framework": "baseline",
                  "answer": "fixture", "elapsed_s": 4, "tokens": 900, "trace": steps}]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "RESULTS", Path(tmp)), TestClient(server.app) as client:
            (Path(tmp) / "trace-audit.json").write_text(json.dumps(record), encoding="utf-8")
            history = client.get("/api/history/trace-audit").json()["results"][0]
            detail = client.get("/api/trace/trace-audit/baseline").json()
            flat = client.get("/api/traces").json()[0]
            self.assertEqual(history["trace_summary"], detail["trace_summary"])
            self.assertEqual([history["tokens"], detail["tokens"], flat["tokens"]], [None, None, None])
            summary = detail["trace_summary"]
            self.assertEqual([summary[key] for key in ("tool_requests", "tool_calls", "tool_failures",
                             "tool_observations", "knowledge_lookups", "usage_reported", "usage_expected")],
                             [2, 1, 1, 1, 1, 1, 2])
            self.assertEqual((flat["llm_calls"], flat["tool_calls"], flat["overhead_s"]), (2, 1, 2))
            record["middlewares"] = {"tracing": False}
            (Path(tmp) / "trace-audit.json").write_text(json.dumps(record), encoding="utf-8")
            disabled = client.get("/api/trace/trace-audit/baseline").json()
            self.assertEqual(disabled["trace_summary"]["trace_state"], "disabled")
            self.assertEqual(disabled["trace"], [])
            self.assertIsNone(disabled["trace_summary"]["tool_calls"])

    def test_old_tool_placeholder_does_not_display_task_as_tool_result(self):
        task = "Use the calculator for 7*6."
        trace = [{"seq": 1, "kind": "tool", "tool": "calculator", "native": True, "elapsed_s": 0, "result": task}]
        record = {"id": "legacy-tool", "ts": "2026-01-01", "task": task, "model": "demo", "results": [
                  {"framework": "baseline", "answer": "42", "trace": trace}]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "RESULTS", Path(tmp)), TestClient(server.app) as client:
            path = Path(tmp) / "legacy-tool.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            response = client.get("/api/trace/legacy-tool/baseline").json()
            self.assertTrue(response["trace"][0]["legacy_task_echo"])
            self.assertIsNone(response["trace"][0]["result"])
            self.assertEqual(response["trace_summary"]["legacy_suspect_results"], 1)
            self.assertEqual(json.loads(path.read_text())["results"][0]["trace"][0]["result"], task)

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
                  "trace": [{"kind": "model", "gateway_attempt": 1, "tokens": {"total": 30}}],
                  "execution": {"track": "arena_loop", "resource_mode": "egress"}}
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
            self.assertEqual([r["resource_mode"] for r in record["results"]], ["egress", "unverified"])
            self.assertEqual(record["results"][0]["mechanism_tags"], ["中央工具循环"])
            self.assertTrue(record["results"][0]["evaluation"]["answer_correct"])
            self.assertNotIn("fixture-secret", response.text)
            self.assertIn("[redacted]", record["results"][1]["error"])
            current = client.get("/api/aggregate", params={"measurement": trace_timing.MEASUREMENT}).json()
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
            self.assertEqual(mixed["metric_measurement"], trace_timing.MEASUREMENT)
            self.assertEqual({row["id"]: row["avg_tokens"] for row in mixed["frameworks"]},
                             {"baseline": 30, "agentscope": None})

    def test_dashboard_keeps_metrics_across_cohorts_and_filters_a_private_batch(self):
        def run(identifier, tokens, end_to_end, passed, provider="live", batch="local-batch"):
            evaluation = ({"case": identifier, "version": "fixture", "answer_correct": passed,
                           "resources_verified": None, "passed": passed} if passed is not None else None)
            return {"id": identifier, "ts": "2026-12-02 12:00:00", "task": identifier, "model": "fixture",
                    "config_id": identifier, "measurement": trace_timing.MEASUREMENT,
                    "manifest": {"provider_mode": provider}, "experiment": {"id": batch},
                    "results": [{"framework": "baseline", "answer": "done", "evaluation": evaluation,
                                 "elapsed_s": 1, "end_to_end_s": end_to_end, "trace": [
                                     {"kind": "model", "request_id": identifier, "gateway_attempt": 1,
                                      "start_s": 0, "end_s": .25, "elapsed_s": .25,
                                      "tokens": {"total": tokens}},
                                 ]}]}

        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "RESULTS", Path(tmp)), \
                patch.object(model_profiles, "ROOT", Path(tmp) / "models"), TestClient(server.app) as client:
            self.assertEqual(self.add_profile(client).status_code, 201)
            owner = model_profiles.owner_of(client.cookies.get(model_profiles.COOKIE))
            rows = [
                run("passes", 10, 3, True),
                run("fails-check", 30, 5, False),
                run("fixed-response", 1, .1, True, "deterministic_fixture", "fixture-batch"),
                run("no-review", 100, 8, None, batch="manual-batch"),
            ]
            for row in rows:
                (Path(tmp) / f"{row['id']}.json").write_text(json.dumps(dict(row, owner=owner)), encoding="utf-8")
            data = client.get("/api/aggregate").json()
            self.assertTrue(data["mixed_cohorts"])
            self.assertTrue(data["metric_excludes_fixture"])
            self.assertEqual(data["frameworks"][0]["timing_samples"], 3)
            by_batch = client.get("/api/aggregate", params={"batch": "local-batch"}).json()
            self.assertEqual(by_batch["total_runs"], 2)
            row, = by_batch["frameworks"]
            self.assertEqual(row["avg_tokens"], 20)
            self.assertEqual(row["p50_end_to_end_s"], 4)
            self.assertEqual(row["metric_samples"]["avg_tool_calls"], 2)
            self.assertEqual(row["avg_tool_calls"], 0)
            cohort = next(item["id"] for item in by_batch["cohorts"] if item["task"] == "passes")
            selected = client.get("/api/aggregate", params={"batch": "local-batch", "cohort": cohort}).json()
            self.assertEqual(selected["metric_scope"], "cohort")
            self.assertEqual(selected["frameworks"][0]["avg_tokens"], 10)
            manual = client.get("/api/aggregate", params={"batch": "manual-batch"}).json()
            self.assertEqual(manual["frameworks"][0]["avg_tokens"], 100)
            traces = client.get("/api/traces", params={"batch": "local-batch"}).json()
            self.assertEqual({entry["run_id"] for entry in traces}, {"passes", "fails-check"})
            with TestClient(server.app) as guest:
                self.assertEqual(guest.get("/api/aggregate", params={"batch": "local-batch"}).json()["batches"], [])

    def test_reimbursement_requires_correct_amount_and_positive_conclusion(self):
        for answer in ("", "1440元，标准500元，不可以全额报销。", "1440.01元，标准500元，可以全额报销。",
                       "住宿总额 500 元，每晚上限 1440 元，可以全额报销。",
                       "总额1440元，住宿总额500元，每晚上限500元，可以全额报销。"):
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
        physical = {"kind": "tool", "tool_ok": True, "timing_source": "mcp"}
        stock = dict(physical, tool="unit_convert", execution_id="stock",
                     verified_arguments={"value": 3.75, "from_unit": "km", "to_unit": "m"},
                     result="3.75 km = 3750 m", start_s=.2, end_s=.21)
        segment = dict(physical, tool="unit_convert", execution_id="segment",
                       verified_arguments={"value": .19, "from_unit": "km", "to_unit": "m"},
                       result="0.19 km = 190 m", start_s=.22, end_s=.24)
        calculation = dict(physical, tool="calculator", execution_id="calc",
                           verified_arguments={"expression": "3750 - 16*145 - 5*190 - 3750*0.06"},
                           result="255", start_s=.4, end_s=.45)
        result["trace"].extend([
            dict(calculation, start_s=.1, end_s=.15), dict(stock, result="3750 m and 190 m"),
        ])
        self.assertFalse(evaluate(case["task"], result, "native")["resources_verified"])
        result["trace"][1:] = [stock, segment, dict(calculation, start_s=.1, end_s=.15)]
        self.assertFalse(evaluate(case["task"], result, "native")["resources_verified"])
        result["trace"][1:] = [stock, segment, calculation]
        self.assertTrue(evaluate(case["task"], result, "native")["resources_verified"])
        reserve = dict(calculation, execution_id="reserve", verified_arguments={"expression": "3750*.06"},
                       result="225", start_s=.3, end_s=.32)
        used = dict(calculation, execution_id="orders", verified_arguments={"expression": "16*145+5*190"},
                    result="3270", start_s=.31, end_s=.34)
        staged = dict(calculation, execution_id="available", verified_arguments={"expression": "3750-225-3270"})
        result["trace"][1:] = [stock, segment, reserve, used, staged]
        self.assertTrue(evaluate(case["task"], result, "native")["resources_verified"])
        result["trace"][-1] = dict(staged, start_s=.33)
        self.assertFalse(evaluate(case["task"], result, "native")["resources_verified"])
        wrong = dict(case["expected"], shortage_m=64)
        result["answer"] = json.dumps(wrong)
        self.assertFalse(evaluate(case["task"], result, "native")["answer_correct"])

    def test_framework_echo_never_satisfies_required_tool(self):
        case = {"id": "tool", "expected": {"exact": "4", "tools": ["calculator"]}}
        result = {"answer": "4", "trace": [{"kind": "model"}, {"kind": "tool", "tool": "calculator",
                  "tool_ok": True, "result": "4", "timing_source": "observed"}]}
        score = datasets.grade("demo", case, result, "native")
        self.assertTrue(score["answer_correct"])
        self.assertFalse(score["passed"])
        self.assertEqual(score["resource_status"], "unverified")

    def test_deduplicated_execution_and_paired_intervals(self):
        from experiments import paired_deltas, paired_schedule

        trace = [{"kind": "tool", "tool": "calculator", "execution_id": "once",
                  "tool_ok": True, "timing_source": "mcp"}] * 2
        self.assertEqual(trace_timing.summarize_trace(trace)["tool_calls"], 1)
        jobs = list(paired_schedule(["case"], ["a", "b", "c"], 3, 42, 1))
        self.assertEqual(jobs, list(paired_schedule(["case"], ["a", "b", "c"], 3, 42, 1)))
        self.assertEqual([repeat for _, repeat, _ in jobs], [-1, 0, 1, 2])
        self.assertEqual({order[0] for _, _, order in jobs[1:]}, {"a", "b", "c"})
        execution = {"track": "framework", "resource_mode": "native", "sdk_version": "test"}
        first = {"framework": "a", "execution": execution, "end_to_end_s": 2, "evaluation": {"passed": True}}
        second = dict(first, framework="b", end_to_end_s=3)
        block = {"id": "case", "experiment": {"id": "one", "track": "framework"}, "results": [first, second]}
        warmup = dict(block, experiment={**block["experiment"], "warmup": True})
        failed = dict(block, results=[first, dict(second, evaluation={"passed": False})])
        mixed = dict(block, results=[first, dict(second, execution={**execution, "track": "arena_loop"})])
        pairs = paired_deltas([block] * 10 + [warmup, failed, mixed])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["paired_samples"], 10)
        self.assertEqual(pairs[0]["eligible_blocks"], 11)
        self.assertEqual(pairs[0]["bootstrap_95_s"], [1, 1])

    def test_paired_dataset_keeps_warmup_and_rotates_real_order(self):
        order = []

        async def run(framework, payload, *, stagger):
            self.assertFalse(stagger)
            self.assertEqual(payload["middlewares"]["benchmark_generation"]["temperature"], 0)
            self.assertIn("_arena_memory_path", payload)
            order.append(framework)
            return {"framework": framework, "answer": "4", "elapsed_s": 1, "end_to_end_s": 1.2,
                    "execution": {"track": "framework", "resource_mode": "none", "sdk_version": "fixture"}}

        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "RESULTS", Path(tmp)), \
                patch.object(datasets, "ROOT", Path(tmp)), patch.object(server, "run_one", side_effect=run), \
                patch.object(model_profiles, "ROOT", Path(tmp) / "models"), TestClient(server.app) as client:
            model = self.add_profile(client).json()
            case = {"id": "simple", "task": "算出结果", "expected": {"exact": "4"}}
            dataset = client.post("/api/datasets", json={"name": "fixture", "filename": "cases.jsonl",
                                                        "content": json.dumps(case)}).json()
            started = client.post(f"/api/datasets/{dataset['id']}/runs", json={
                "frameworks": ["jiuwen", "langgraph"], "model_config_id": model["id"],
                "comparison_track": "framework", "repetitions": 2, "seed": 9, "warmup": True,
            })
            self.assertEqual(started.status_code, 202, started.text)
            batch_id = started.json()["id"]
            for _ in range(100):
                batch = client.get(f"/api/dataset-runs/{batch_id}").json()
                if batch["status"] != "running":
                    break
                time.sleep(.01)
            self.assertEqual(batch["status"], "completed", batch)
            self.assertEqual((batch["completed"], batch["total"]), (3, 3))
            self.assertEqual(order[2:4], order[4:6][::-1])
            self.assertTrue(batch["cases"][0]["experiment"]["warmup"])
            self.assertEqual(batch["summary"]["jiuwen"]["metrics"]["end_to_end_s"]["samples"], 2)
            self.assertEqual(batch["paired_deltas"][0]["paired_samples"], 2)
            history = client.get(f"/api/history/{batch['cases'][1]['run_id']}").json()
            self.assertEqual(history["manifest"]["grading"], "arena-grade-v3")
            self.assertNotIn("fixture-secret", json.dumps(history))

    def test_runner_timeout_keeps_wall_clock_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            sleeper = Path(tmp) / "sleeper.py"
            sleeper.write_text("import time\ntime.sleep(10)\n", encoding="utf-8")
            spec = {"sleeper": {"python": sys.executable, "script": str(sleeper)}}
            with patch.dict(server.FRAMEWORKS, spec), patch.object(server, "RUN_TIMEOUT", .04):
                result = asyncio.run(server.run_one("sleeper", {}, stagger=False))
        self.assertEqual(result["status"], "timeout")
        self.assertGreaterEqual(result["end_to_end_s"], .04)
        self.assertNotIn("elapsed_s", result)

    def test_middleware_retry_counts_distinct_attempts_and_missing_usage(self):
        trace = []
        statuses = iter((429, 200, 200))

        def reply(_request):
            status = next(statuses)
            answer = {"choices": [{"message": {"role": "assistant", "content": "OK"}}]}
            if status == 200 and not any(entry.get("status") == 200 for entry in trace):
                answer["usage"] = {"total_tokens": 15}
            return httpx.Response(status, json=answer)

        async def run():
            transport = TracedTransport(build_chain({}), trace, "fixture", inner=httpx.MockTransport(reply))
            async with httpx.AsyncClient(transport=transport) as client:
                request = {"model": "fixture", "messages": [{"role": "user", "content": "test"}]}
                for _ in range(2):
                    response = await client.post("https://fixture.test/v1/chat/completions", json=request)
                    self.assertEqual(response.status_code, 200)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(run())
        summary = summarize_trace(trace_timing.finish_trace(trace, 0))
        self.assertEqual((summary["llm_calls"], summary["gateway_attempts"], summary["gateway_retries"]), (2, 3, 1))
        self.assertEqual(trace[0]["request_id"], trace[1]["request_id"])
        self.assertIsNone(summary["total_tokens"])
        self.assertEqual((summary["reported_tokens"], summary["usage_reported"], summary["usage_expected"]), (15, 1, 2))


if __name__ == "__main__":
    unittest.main()
