"""Verify default model client ownership without Azure or model requests."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from azure.identity import DefaultAzureCredential
from langchain.agents.middleware import TodoListMiddleware
from langchain_azure_ai.chat_models import AzureAIOpenAIApiChatModel
from openai import OpenAI

SAMPLE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SAMPLE_DIR))
SPEC = importlib.util.spec_from_file_location(
    "deep_research_main", SAMPLE_DIR / "main.py"
)
assert SPEC is not None and SPEC.loader is not None
main = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(main)


class MainLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def test_agent_uses_default_backend_and_keeps_todo_middleware(self) -> None:
        with patch("agent.create_deep_agent") as create_agent:
            main.build_agent(MagicMock(), MagicMock(), [], MagicMock())
        options = create_agent.call_args.kwargs
        self.assertNotIn("backend", options)
        self.assertEqual(
            [type(middleware) for middleware in options["middleware"]],
            [TodoListMiddleware],
        )

    def test_main_relies_on_host_tracing_without_second_tracer(self) -> None:
        self.assertFalse(hasattr(main, "enable_auto_tracing"))

    async def exercise(
        self,
        failure: str | None,
        *,
        content_setting: str | None = None,
    ) -> None:
        credential = MagicMock(spec=DefaultAzureCredential)
        credential.__enter__.return_value = credential
        credential.__exit__.return_value = False
        project = MagicMock()
        endpoint = OpenAI(
            base_url=f"https://model-{uuid4().hex}.invalid/openai/v1",
            api_key="test-token",
        )
        project.get_openai_client.return_value = endpoint
        saver = MagicMock()
        saver.__aenter__ = AsyncMock(return_value=saver)
        saver.__aexit__ = AsyncMock(return_value=False)
        models: list[AzureAIOpenAIApiChatModel] = []

        def close_credential(*exception: Any) -> bool:
            for model in models:
                self.assertTrue(model.root_client.is_closed())
                self.assertTrue(model.root_async_client.is_closed())
            return False

        credential.__exit__.side_effect = close_credential

        def create_model(**options: Any) -> AzureAIOpenAIApiChatModel:
            self.assertNotIn("http_client", options)
            self.assertNotIn("http_async_client", options)
            self.assertNotIn("base_url", options)
            self.assertNotIn("api_key", options)
            self.assertEqual(
                options["project_endpoint"], "https://example.invalid/project"
            )
            self.assertIs(options["credential"], credential)
            if failure == "model":
                raise RuntimeError("model failed")
            model = AzureAIOpenAIApiChatModel(**options)
            models.append(model)
            return model

        async def load_tools(received: Any) -> list[Any]:
            self.assertIs(received, credential)
            self.assertFalse(models[0].root_client.is_closed())
            self.assertFalse(models[0].root_async_client.is_closed())
            if failure == "tools":
                raise RuntimeError("tools failed")
            return []

        content_variable = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
        legacy_variable = "AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED"

        async def run_host(**options: Any) -> None:
            self.assertEqual(options, {})
            self.assertIsNone(os.environ.get(legacy_variable))
            self.assertEqual(os.environ.get(content_variable), content_setting)
            self.assertFalse(models[0].root_client.is_closed())
            self.assertFalse(models[0].root_async_client.is_closed())
            credential.__exit__.assert_not_called()
            saver.__aexit__.assert_not_awaited()
            if failure == "cancel":
                raise asyncio.CancelledError
            if failure == "run":
                raise RuntimeError("run failed")

        graph = MagicMock()
        export_tool = MagicMock()
        host = MagicMock(return_value=MagicMock(run_async=run_host))
        if failure == "endpoint":
            project.get_openai_client.side_effect = RuntimeError("endpoint failed")
        if failure == "checkpoint":
            saver.__aenter__.side_effect = RuntimeError("checkpoint failed")
        if failure == "checkpoint_exit":
            saver.__aexit__.side_effect = RuntimeError("checkpoint_exit failed")
        if failure == "graph":
            graph.side_effect = RuntimeError("graph failed")
        if failure == "export":
            export_tool.side_effect = RuntimeError("export failed")
        if failure == "host":
            host.side_effect = RuntimeError("host failed")
        with ExitStack() as resources:
            resources.enter_context(
                patch(
                    "langchain_azure_ai._resources.AIProjectClient",
                    return_value=project,
                )
            )
            resources.enter_context(
                patch.dict(
                    os.environ,
                    {
                        "FOUNDRY_PROJECT_ENDPOINT": "https://example.invalid/project",
                        "PORT": "8088",
                    },
                )
            )
            os.environ.pop(legacy_variable, None)
            if content_setting is None:
                os.environ.pop(content_variable, None)
            else:
                os.environ[content_variable] = content_setting
            for name, value in {
                "load_dotenv": MagicMock(),
                "DefaultAzureCredential": MagicMock(return_value=credential),
                "AzureAIOpenAIApiChatModel": create_model,
                "load_tools": load_tools,
                "FoundryCheckpointSaver": MagicMock(return_value=saver),
                "create_report_export_tool": export_tool,
                "build_agent": graph,
                "ResponsesHostServer": host,
            }.items():
                resources.enter_context(patch.object(main, name, value))
            try:
                if failure == "cancel":
                    with self.assertRaises(asyncio.CancelledError):
                        await main.main()
                elif failure:
                    with self.assertRaisesRegex(RuntimeError, f"{failure} failed"):
                        await main.main()
                else:
                    await main.main()
                credential.__exit__.assert_called_once()
                for model in models:
                    self.assertTrue(model.root_client.is_closed())
                    self.assertTrue(model.root_async_client.is_closed())
                    self.assertTrue(model.use_responses_api)
                    self.assertEqual(model.output_version, "responses/v1")
                    self.assertTrue(endpoint.is_closed())
                if failure not in {
                    "endpoint",
                    "model",
                    "tools",
                    "checkpoint",
                }:
                    saver.__aexit__.assert_awaited_once()
                self.assertIsNone(os.environ.get(legacy_variable))
                self.assertEqual(os.environ.get(content_variable), content_setting)
            finally:
                endpoint.close()
                for model in models:
                    model.root_client.close()
                    await model.root_async_client.close()

    async def test_shutdown_closes_default_clients_and_credential(self) -> None:
        await self.exercise(None)

    async def test_startup_and_host_failures_close_owned_resources(self) -> None:
        for failure in (
            "endpoint",
            "model",
            "tools",
            "checkpoint",
            "graph",
            "export",
            "host",
            "run",
            "checkpoint_exit",
        ):
            with self.subTest(failure=failure):
                await self.exercise(failure)

    async def test_host_cancellation_closes_owned_resources(self) -> None:
        await self.exercise("cancel")

    async def test_content_opt_out_passes_to_host(self) -> None:
        await self.exercise(None, content_setting="false")

    def test_host_tracing_default_and_opt_out_preserve_spans(self) -> None:
        probe = """
import asyncio, importlib.util, json, os, sys
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from starlette.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry import trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import azure.ai.agentserver.core._tracing as core_tracing

sample_dir = Path(sys.argv[1])
sys.path.insert(0, str(sample_dir))
spec = importlib.util.spec_from_file_location(
    "deep_research_main", sample_dir / "main.py"
)
assert spec is not None and spec.loader is not None
sample_main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sample_main)

class ScriptedModel(GenericFakeChatModel):
    @property
    def root_client(self) -> Any:
        client = MagicMock()
        client.__enter__.return_value = client
        return client
    @property
    def root_async_client(self) -> Any:
        client = AsyncMock()
        client.__aenter__.return_value = client
        return client
    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedModel":
        return self
    def get_num_tokens_from_messages(
        self, messages: list[BaseMessage], tools: Sequence[Any] | None = None
    ) -> int:
        return sum(len(str(m.content)) // 4 for m in messages)

orig_cfg = core_tracing._configure_tracing
captured_cfg: dict[str, Any] = {}
def spy_cfg(**kwargs: Any) -> None:
    captured_cfg.update(kwargs)
    orig_cfg(
        connection_string=None,
        enable_sensitive_data=kwargs["enable_sensitive_data"],
        instrumentation_options=kwargs.get("instrumentation_options"),
    )

secret_prompt = "SECRET_PROMPT_MARKER_987"
secret_report = "# Report\\nSECRET_REPORT_MARKER_654\\n[1] https://example.org"
conn_str = (
    "InstrumentationKey=00000000-0000-0000-0000-000000000000;"
    "IngestionEndpoint=https://eastus-8.in.applicationinsights.azure.com/"
)

storage = MagicMock()
storage.__enter__.return_value = storage
storage.account_name = "reports"
container = storage.get_container_client.return_value
container.get_container_properties.return_value.public_access = None
blob_url = "https://reports.blob.core.windows.net/reports/abc/report-v1.md"
storage.get_blob_client.return_value = MagicMock(url=blob_url)

exporter = InMemorySpanExporter()
real_host_cls = sample_main.ResponsesHostServer

class BoundHostServer(real_host_cls):
    async def run_async(self, **kwargs: Any) -> None:
        trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
        def invoke() -> None:
            with TestClient(self.app) as client:
                payload = {"input": secret_prompt, "stream": False}
                resp = client.post("/responses", json=payload)
                resp.raise_for_status()
        await asyncio.to_thread(invoke)

@asynccontextmanager
async def fake_saver():
    yield InMemorySaver()

async def fake_tools(_cred: Any) -> list[Any]:
    return []

def tool_msg(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )

def build_fake_model(**_kwargs: Any) -> ScriptedModel:
    return ScriptedModel(
        disable_streaming=True,
        messages=iter([
            tool_msg(
                "write_file",
                {"file_path": "/report-v1.md", "content": secret_report},
                "call_1",
            ),
            tool_msg("publish_report", {"report_name": "report-v1.md"}, "call_2"),
            AIMessage(content="Published SECRET_REPLY_MARKER_321"),
        ]),
    )

cred = MagicMock()
cred.__enter__.return_value = cred

with (
    TemporaryDirectory() as tmp,
    patch.object(core_tracing, "_configure_tracing", side_effect=spy_cfg),
    patch("report_export.BlobServiceClient", return_value=storage),
    patch.object(sample_main, "load_dotenv"),
    patch.object(sample_main, "DefaultAzureCredential", return_value=cred),
    patch.object(
        sample_main, "AzureAIOpenAIApiChatModel", side_effect=build_fake_model
    ),
    patch.object(sample_main, "load_tools", side_effect=fake_tools),
    patch.object(sample_main, "FoundryCheckpointSaver", side_effect=fake_saver),
    patch.object(sample_main, "ResponsesHostServer", BoundHostServer),
):
    os.environ["AGENTSERVER_STATE_ROOT"] = tmp
    os.environ["FOUNDRY_PROJECT_ENDPOINT"] = "https://example.invalid/project"
    os.environ["REPORT_STORAGE_ACCOUNT_URL"] = "https://reports.blob.core.windows.net"
    os.environ["REPORT_STORAGE_CONTAINER"] = "reports"
    os.environ["APPLICATIONINSIGHTS_CONNECTION_STRING"] = conn_str

    asyncio.run(sample_main.main())

    def attrs_map(obj: Any) -> dict[str, str]:
        return {k: str(v) for k, v in (obj.attributes or {}).items()}

    spans = exporter.get_finished_spans()
    dump = json.dumps([
        {
            "name": s.name,
            "attrs": attrs_map(s),
            "events": [{"name": e.name, "attrs": attrs_map(e)} for e in s.events],
        }
        for s in spans
    ])
    print(json.dumps({
        "connection_string": captured_cfg.get("connection_string"),
        "enable_sensitive_data": captured_cfg.get("enable_sensitive_data"),
        "span_names": [s.name for s in spans],
        "has_prompt": secret_prompt in dump,
        "has_report": "SECRET_REPORT_MARKER_654" in dump,
        "has_reply": "SECRET_REPLY_MARKER_321" in dump,
    }))
"""

        def run_probe(extra_env: dict[str, str]) -> dict[str, Any]:
            env = os.environ.copy()
            for key in (
                "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT",
                "AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED",
                "OTEL_SDK_DISABLED",
            ):
                env.pop(key, None)
            env.update(extra_env)
            proc = subprocess.run(
                [sys.executable, "-c", probe, str(SAMPLE_DIR)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            return json.loads(lines[-1])

        default_run = run_probe({})
        opt_out_run = run_probe(
            {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "false"}
        )

        expected_spans = [
            "chat",
            "execute_tool write_file",
            "chat",
            "execute_tool publish_report",
            "chat",
            "invoke_agent foundry-deep-research-agent",
        ]
        self.assertEqual(default_run["span_names"], expected_spans)
        self.assertEqual(opt_out_run["span_names"], expected_spans)
        self.assertTrue(default_run["enable_sensitive_data"])
        self.assertFalse(opt_out_run["enable_sensitive_data"])
        self.assertTrue(
            default_run["connection_string"].startswith("InstrumentationKey=")
        )
        self.assertEqual(
            opt_out_run["connection_string"], default_run["connection_string"]
        )
        self.assertTrue(default_run["has_prompt"])
        self.assertTrue(default_run["has_report"])
        self.assertTrue(default_run["has_reply"])
        self.assertFalse(opt_out_run["has_prompt"])
        self.assertFalse(opt_out_run["has_report"])
        self.assertFalse(opt_out_run["has_reply"])


if __name__ == "__main__":
    unittest.main()
