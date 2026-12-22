import json
import re
import time
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

import pytest
from azure.core.credentials import AccessToken

from langchain_azure_dynamic_sessions import SessionsPythonREPLTool
from langchain_azure_dynamic_sessions.tools.sessions import (
    _access_token_provider_factory,
)

POOL_MANAGEMENT_ENDPOINT = "https://westus2.dynamicsessions.io/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/sessions-rg/sessionPools/my-pool"


def test_default_access_token_provider_returns_token() -> None:
    access_token_provider = _access_token_provider_factory()
    with mock.patch(
        "azure.identity.DefaultAzureCredential.get_token"
    ) as mock_get_token:
        mock_get_token.return_value = AccessToken("token_value", 0)
        access_token = access_token_provider()
        assert access_token == "token_value"


def test_default_access_token_provider_returns_cached_token() -> None:
    access_token_provider = _access_token_provider_factory()
    with mock.patch(
        "azure.identity.DefaultAzureCredential.get_token"
    ) as mock_get_token:
        mock_get_token.return_value = AccessToken(
            "token_value", int(time.time() + 1000)
        )
        access_token = access_token_provider()
        assert access_token == "token_value"
        assert mock_get_token.call_count == 1

        mock_get_token.return_value = AccessToken(
            "new_token_value", int(time.time() + 1000)
        )
        access_token = access_token_provider()
        assert access_token == "token_value"
        assert mock_get_token.call_count == 1


def test_default_access_token_provider_refreshes_expiring_token() -> None:
    access_token_provider = _access_token_provider_factory()
    with mock.patch(
        "azure.identity.DefaultAzureCredential.get_token"
    ) as mock_get_token:
        mock_get_token.return_value = AccessToken("token_value", int(time.time() - 1))
        access_token = access_token_provider()
        assert access_token == "token_value"
        assert mock_get_token.call_count == 1

        mock_get_token.return_value = AccessToken(
            "new_token_value", int(time.time() + 1000)
        )
        access_token = access_token_provider()
        assert access_token == "new_token_value"
        assert mock_get_token.call_count == 2


@mock.patch("requests.post")
@mock.patch("azure.identity.DefaultAzureCredential.get_token")
def test_code_execution_calls_api(
    mock_get_token: mock.MagicMock, mock_post: mock.MagicMock
) -> None:
    tool = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)
    mock_post.return_value.json.return_value = {
        "$id": "1",
        "properties": {
            "$id": "2",
            "status": "Success",
            "stdout": "hello world\n",
            "stderr": "",
            "result": "",
            "executionTimeInMilliseconds": 33,
        },
    }
    mock_get_token.return_value = AccessToken("token_value", int(time.time() + 1000))

    result = tool.run("print('hello world')")

    assert json.loads(result) == {
        "result": "",
        "stdout": "hello world\n",
        "stderr": "",
    }

    api_url = f"{POOL_MANAGEMENT_ENDPOINT}/code/execute"
    headers = {
        "Authorization": "Bearer token_value",
        "Content-Type": "application/json",
        "User-Agent": mock.ANY,
    }
    body = {
        "properties": {
            "codeInputType": "inline",
            "executionType": "synchronous",
            "code": "print('hello world')",
        }
    }
    mock_post.assert_called_once_with(mock.ANY, headers=headers, json=body)

    called_headers = mock_post.call_args.kwargs["headers"]
    assert re.match(
        r"^langchain-azure-dynamic-sessions/\d+\.\d+\.\d+.* \(Language=Python\)",
        called_headers["User-Agent"],
    )

    called_api_url = mock_post.call_args.args[0]
    assert called_api_url.startswith(api_url)


@mock.patch("requests.post")
@mock.patch("azure.identity.DefaultAzureCredential.get_token")
def test_uses_specified_session_id(
    mock_get_token: mock.MagicMock, mock_post: mock.MagicMock
) -> None:
    tool = SessionsPythonREPLTool(
        pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT,
        session_id="00000000-0000-0000-0000-000000000003",
    )
    mock_post.return_value.json.return_value = {
        "$id": "1",
        "properties": {
            "$id": "2",
            "status": "Success",
            "stdout": "",
            "stderr": "",
            "result": "2",
            "executionTimeInMilliseconds": 33,
        },
    }
    mock_get_token.return_value = AccessToken("token_value", int(time.time() + 1000))
    tool.run("1 + 1")
    call_url = mock_post.call_args.args[0]
    parsed_url = urlparse(call_url)
    call_identifier = parse_qs(parsed_url.query)["identifier"][0]
    assert call_identifier == "00000000-0000-0000-0000-000000000003"


def test_sanitizes_input() -> None:
    tool = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)
    with mock.patch("requests.post") as mock_post:
        mock_post.return_value.json.return_value = {
            "$id": "1",
            "properties": {
                "$id": "2",
                "status": "Success",
                "stdout": "",
                "stderr": "",
                "result": "",
                "executionTimeInMilliseconds": 33,
            },
        }
        tool.run("```python\nprint('hello world')\n```")
        body = mock_post.call_args.kwargs["json"]
        assert body["properties"]["code"] == "print('hello world')"


def test_does_not_sanitize_input() -> None:
    tool = SessionsPythonREPLTool(
        pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT, sanitize_input=False
    )
    with mock.patch("requests.post") as mock_post:
        mock_post.return_value.json.return_value = {
            "$id": "1",
            "properties": {
                "$id": "2",
                "status": "Success",
                "stdout": "",
                "stderr": "",
                "result": "",
                "executionTimeInMilliseconds": 33,
            },
        }
        tool.run("```python\nprint('hello world')\n```")
        body = mock_post.call_args.kwargs["json"]
        assert body["properties"]["code"] == "```python\nprint('hello world')\n```"


def test_each_instance_gets_unique_session_id() -> None:
    tool1 = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)
    tool2 = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)
    assert tool1.session_id != tool2.session_id


def test_uses_custom_access_token_provider() -> None:
    def custom_access_token_provider() -> str:
        return "custom_token"

    tool = SessionsPythonREPLTool(
        pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT,
        access_token_provider=custom_access_token_provider,
    )

    with mock.patch("requests.post") as mock_post:
        mock_post.return_value.json.return_value = {
            "$id": "1",
            "properties": {
                "$id": "2",
                "status": "Success",
                "stdout": "",
                "stderr": "",
                "result": "",
                "executionTimeInMilliseconds": 33,
            },
        }
        tool.run("print('hello world')")
        headers = mock_post.call_args.kwargs["headers"]
        assert headers["Authorization"] == "Bearer custom_token"


@mock.patch("azure.identity.DefaultAzureCredential.get_token")
def test_delete_session_resets_id_and_runs_async(
    mock_get_token: mock.MagicMock,
) -> None:
    tool = SessionsPythonREPLTool(
        pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT,
        session_id="00000000-0000-0000-0000-000000000003",
    )
    mock_get_token.return_value = AccessToken("token_value", int(time.time() + 1000))

    with mock.patch(
        "langchain_azure_dynamic_sessions.tools.sessions.threading.Thread"
    ) as mock_thread:
        mock_thread_instance = mock.Mock()
        mock_thread.return_value = mock_thread_instance

        original_session_id = tool.session_id
        tool.delete_session()

    assert tool.session_id != original_session_id
    mock_thread.assert_called_once()
    assert mock_thread.call_args.kwargs["daemon"] is True
    mock_thread_instance.start.assert_called_once()


@mock.patch("requests.delete")
@mock.patch("azure.identity.DefaultAzureCredential.get_token")
def test_delete_session_sync_calls_api(
    mock_get_token: mock.MagicMock, mock_delete: mock.MagicMock
) -> None:
    tool = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)
    mock_get_token.return_value = AccessToken("token_value", int(time.time() + 1000))

    tool._delete_session_sync("00000000-0000-0000-0000-000000000003")

    mock_delete.assert_called_once_with(
        mock.ANY,
        headers={
            "Authorization": mock.ANY,
            "User-Agent": mock.ANY,
        },
    )
    called_headers = mock_delete.call_args.kwargs["headers"]
    assert called_headers["Authorization"].endswith("token_value")
    called_api_url = mock_delete.call_args.args[0]
    assert called_api_url.startswith(f"{POOL_MANAGEMENT_ENDPOINT}/session")
    parsed_url = urlparse(called_api_url)
    parsed_qs = parse_qs(parsed_url.query)
    assert parsed_qs["identifier"][0] == "00000000-0000-0000-0000-000000000003"
    assert parsed_qs["api-version"][0] == "2025-10-02-preview"


def test_close_calls_delete_session() -> None:
    tool = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)

    with mock.patch.object(
        SessionsPythonREPLTool, "delete_session", autospec=True
    ) as mock_delete_session:
        tool.close()

    mock_delete_session.assert_called_once_with(tool)


def test_context_manager_closes_session() -> None:
    tool = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)

    with mock.patch.object(
        SessionsPythonREPLTool, "close", autospec=True
    ) as mock_close:
        with tool as entered_tool:
            assert entered_tool is tool

    mock_close.assert_called_once_with(tool)


def test_does_not_delete_session_after_invocation_by_default() -> None:
    tool = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)

    with (
        mock.patch.object(
            SessionsPythonREPLTool, "execute", autospec=True
        ) as mock_execute,
        mock.patch.object(
            SessionsPythonREPLTool, "delete_session", autospec=True
        ) as mock_delete_session,
    ):
        mock_execute.return_value = {
            "result": "2",
            "stdout": "",
            "stderr": "",
        }

        tool.run("1 + 1")

    mock_delete_session.assert_not_called()


def test_deletes_session_after_invocation_when_configured() -> None:
    tool = SessionsPythonREPLTool(
        pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT,
        delete_session_after_invocation=True,
    )

    with (
        mock.patch.object(
            SessionsPythonREPLTool, "execute", autospec=True
        ) as mock_execute,
        mock.patch.object(
            SessionsPythonREPLTool, "delete_session", autospec=True
        ) as mock_delete_session,
    ):
        mock_execute.return_value = {
            "result": "2",
            "stdout": "",
            "stderr": "",
        }

        tool.run("1 + 1")

    mock_delete_session.assert_called_once_with(tool)


def test_upload_file_requires_data_or_local_file_path() -> None:
    tool = SessionsPythonREPLTool(pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT)
    with pytest.raises(ValueError, match="data or local_file_path must be provided"):
        tool.upload_file()


@mock.patch("requests.request")
def test_upload_file_closes_local_file(
    mock_request: mock.MagicMock, tmp_path: Path
) -> None:
    local_file = tmp_path / "data.txt"
    local_file.write_bytes(b"hello")
    mock_request.return_value.json.return_value = {
        "value": [{"properties": {"filename": "data.txt", "size": 5}}]
    }
    tool = SessionsPythonREPLTool(
        pool_management_endpoint=POOL_MANAGEMENT_ENDPOINT,
        access_token_provider=lambda: "token",
    )

    metadata = tool.upload_file(local_file_path=str(local_file))

    assert metadata.filename == "data.txt"
    uploaded = mock_request.call_args.kwargs["files"][0][1]
    assert uploaded[0] == "data.txt"
    assert uploaded[1].closed
