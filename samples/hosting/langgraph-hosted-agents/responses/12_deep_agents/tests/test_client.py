"""Offline checks for named downloads and latest-response/session chaining."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, call, patch

import httpx
from azure.core.exceptions import HttpResponseError
from openai import OpenAI, omit
from openai.types.responses import Response

SAMPLE_DIR = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "deep_research_demo_client", SAMPLE_DIR / "client.py"
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = demo
SPEC.loader.exec_module(demo)

REPORT = b"# Report v1\nEvidence https://example.org/source"
REVISED = REPORT + b"\n\n## Recovery limitations\nOnly saved state is restored."


def response(
    identifier: str,
    report_name: str | None = None,
    content: bytes = REPORT,
    download_url: str | None = None,
) -> Any:
    result = MagicMock(spec=Response)
    result.id = identifier
    result.status = "completed"
    result.error = None
    result.model_extra = {"agent_session_id": "session-test"}
    result.output_text = content.decode()
    output = []
    if report_name:
        output = [
            {
                "type": "function_call",
                "name": "publish_report",
                "call_id": "export",
                "arguments": json.dumps({"report_name": report_name}),
            },
            {
                "type": "function_call_output",
                "call_id": "export",
                "output": json.dumps(
                    {
                        "file_path": f"/{report_name}",
                        "download_url": download_url or report_url(report_name),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                ),
            },
        ]
    result.model_dump.return_value = {"output": output}
    return result


def report_url(report_name: str) -> str:
    return f"https://reports.blob.core.windows.net/reports/{'a' * 32}/{report_name}"


class ClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.credential = MagicMock()
        environment = patch.dict(
            os.environ,
            {
                "REPORT_STORAGE_ACCOUNT_URL": "https://reports.blob.core.windows.net",
                "REPORT_STORAGE_CONTAINER": "reports",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)

    def test_demo_chains_latest_ids_and_downloads_both_names(self) -> None:
        client = MagicMock()
        client.responses.create.side_effect = [
            response("first", "report-v1.md"),
            response("read"),
            response("revised", "report-v2.md", REVISED),
            response("reread", content=REVISED),
        ]

        sessions: set[str] = set()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(demo.BlobClient, "from_blob_url") as download,
            patch("builtins.print"),
        ):
            blob = download.return_value.__enter__.return_value
            blob.download_blob.return_value.readall.side_effect = [REPORT, REVISED]
            demo.run_demo(client, Path(directory), sessions, self.credential)
            self.assertEqual((Path(directory) / "report-v1.md").read_bytes(), REPORT)
            self.assertEqual((Path(directory) / "report-v2.md").read_bytes(), REVISED)
        self.assertEqual(
            download.call_args_list,
            [
                call(report_url(name), credential=self.credential)
                for name in ("report-v1.md", "report-v2.md")
            ],
        )
        self.assertEqual(
            blob.download_blob.call_args_list,
            [call(timeout=30), call(timeout=30)],
        )
        requests = [
            invocation.kwargs for invocation in client.responses.create.call_args_list
        ]
        self.assertEqual(
            [request["previous_response_id"] for request in requests],
            [omit, "first", "read", "revised"],
        )
        self.assertEqual(requests[0]["extra_body"], {})
        self.assertTrue(
            all(
                request["extra_body"] == {"agent_session_id": "session-test"}
                for request in requests[1:]
            )
        )
        self.assertEqual(sessions, {"session-test"})
        for request in requests:
            for internal_name in (
                "research-agent",
                "read_file",
                "write_file",
                "edit_file",
                "publish_report",
            ):
                self.assertNotIn(internal_name, request["input"])
        self.assertIn("primary sources", requests[0]["input"])
        self.assertIn("report-v1.md", requests[0]["input"])
        self.assertIn("download link", requests[0]["input"])
        self.assertIn("Recovery limitations", requests[2]["input"])
        self.assertIn("report-v2.md", requests[2]["input"])
        self.assertIn("citations", requests[2]["input"])
        self.assertIn("without changing", requests[2]["input"])

    def test_handled_failure_creates_no_local_download(self) -> None:
        result = response("failed-publication")
        result.model_dump.return_value = {
            "output": [
                {
                    "type": "function_call",
                    "name": "publish_report",
                    "call_id": "publish",
                    "arguments": '{"report_name":"report-v1.md"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "publish",
                    "output": "Publishing failed. The saved report remains available for editing. No download link was created.",
                },
            ]
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(demo.BlobClient, "from_blob_url") as download,
        ):
            with self.assertRaisesRegex(RuntimeError, "failed-publication"):
                demo.download_report(
                    result, "report-v1.md", Path(directory), self.credential
                )
            download.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_first_wire_request_omits_null_previous_response_id(self) -> None:
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "id": "first",
                    "object": "response",
                    "status": "completed",
                    "output": [],
                },
            )

        with (
            httpx.Client(transport=httpx.MockTransport(respond)) as transport,
            OpenAI(
                base_url="https://example.invalid",
                api_key="test",
                http_client=cast(Any, transport),
            ) as client,
            tempfile.TemporaryDirectory() as directory,
            patch("builtins.print"),
            self.assertRaisesRegex(RuntimeError, "No download link"),
        ):
            demo.run_demo(client, Path(directory), set(), self.credential)
        self.assertEqual(len(requests), 1)
        self.assertNotIn("previous_response_id", requests[0])

    def test_download_mismatch_creates_no_file(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(demo.BlobClient, "from_blob_url") as download,
        ):
            blob = download.return_value.__enter__.return_value
            blob.download_blob.return_value.readall.return_value = b"truncated"
            with self.assertRaisesRegex(RuntimeError, "digest"):
                demo.download_report(
                    response("original", "report-v1.md"),
                    "report-v1.md",
                    Path(directory),
                    self.credential,
                )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_signed_or_unexpected_url_is_rejected_before_download(self) -> None:
        url = report_url("report-v1.md")
        for invalid_url in (
            f"{url}?sig=test",
            f"{url}#report",
            url.replace("reports.blob", "other.blob"),
            url.replace("/reports/", "/other/"),
            report_url("report-v2.md"),
        ):
            with (
                self.subTest(url=invalid_url),
                patch.object(demo.BlobClient, "from_blob_url") as download,
                self.assertRaisesRegex(RuntimeError, "selected report and Storage"),
            ):
                demo.download_report(
                    response("original", "report-v1.md", download_url=invalid_url),
                    "report-v1.md",
                    Path("unused"),
                    self.credential,
                )
            download.assert_not_called()

    def test_unauthorized_download_creates_no_file(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(demo.BlobClient, "from_blob_url") as download,
        ):
            blob = download.return_value.__enter__.return_value
            blob.download_blob.side_effect = HttpResponseError("Forbidden")
            with self.assertRaisesRegex(HttpResponseError, "Forbidden"):
                demo.download_report(
                    response("original", "report-v1.md"),
                    "report-v1.md",
                    Path(directory),
                    self.credential,
                )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_changed_session_is_rejected_but_both_are_remembered(self) -> None:
        client = MagicMock()
        first, second = response("first"), response("second")
        second.model_extra = {"agent_session_id": "different-session"}
        client.responses.create.side_effect = [first, second]
        sessions: set[str] = set()
        with (
            patch.object(demo, "download_report"),
            patch("builtins.print"),
            self.assertRaisesRegex(RuntimeError, "hosted session"),
        ):
            demo.run_demo(client, Path("unused"), sessions, self.credential)
        self.assertEqual(sessions, {"session-test", "different-session"})

    def test_e2e_check_export_strips_trailing_punctuation_from_answer_urls(
        self,
    ) -> None:
        e2e_path = SAMPLE_DIR.parents[1] / "tests" / "run_samples_e2e.py"
        spec = importlib.util.spec_from_file_location("run_samples_e2e", e2e_path)
        assert spec is not None and spec.loader is not None
        e2e = importlib.util.module_from_spec(spec)
        with patch("dotenv.load_dotenv"):
            sys.modules[spec.name] = e2e
            spec.loader.exec_module(e2e)

        report_text = REPORT.decode("utf-8")
        digest = hashlib.sha256(REPORT).hexdigest()
        url = report_url("report-v1.md")
        storage = MagicMock()
        downloaded = storage.get_blob_client.return_value.download_blob.return_value
        downloaded.properties.content_settings.content_disposition = (
            'attachment; filename="report-v1.md"'
        )
        downloaded.readall.return_value = REPORT

        def make_payload(rendered_url: str) -> dict[str, Any]:
            return {
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-publish",
                        "name": "publish_report",
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call-publish",
                        "output": json.dumps(
                            {
                                "download_url": url,
                                "file_path": "/report-v1.md",
                                "sha256": digest,
                            }
                        ),
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": (
                                    f"Published to {rendered_url} (SHA256 {digest}). "
                                    "Use Entra identity with Storage Blob read access."
                                ),
                            }
                        ],
                    },
                ]
            }

        with patch("builtins.print"):
            for suffix in (".", ",", ";", ":"):
                with self.subTest(suffix=suffix):
                    blob_names: set[str] = set()
                    checked = e2e._deep_agents_check_export(
                        make_payload(f"{url}{suffix}"),
                        report_text,
                        blob_names,
                        storage,
                        "report-v1.md",
                    )
                    self.assertEqual(checked, url)

            with self.assertRaisesRegex(AssertionError, "exact download URL"):
                e2e._deep_agents_check_export(
                    make_payload(f"{url}?sig=test."),
                    report_text,
                    set(),
                    storage,
                    "report-v1.md",
                )


if __name__ == "__main__":
    unittest.main()
