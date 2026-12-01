"""Unit tests for agent prebuilt helper functions."""

import base64
from typing import Any
from unittest.mock import MagicMock

import pytest

try:
    from azure.ai.agents import AgentsClient
    from azure.ai.agents.models import (
        Agent,
        CodeInterpreterToolDefinition,
        FilePurpose,
        FunctionToolDefinition,
        RequiredFunctionToolCall,
        RequiredFunctionToolCallDetails,
        SubmitToolOutputsAction,
        SubmitToolOutputsDetails,
        ThreadRun,
    )
except ImportError:
    pytest.skip("Agents V1 not available", allow_module_level=True)


from langchain_core.messages import HumanMessage, ToolMessage

from langchain_azure_ai.agents._v1.prebuilt.declarative import (
    PromptBasedAgentNode,
    _agent_has_code_interpreter,
    _upload_file_blocks,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_agent(tools: Any = None) -> MagicMock:
    """Return a mock Agent with the given tools list."""
    agent = MagicMock()
    agent.tools = tools
    return agent


def _make_client(file_id: str = "file-abc") -> MagicMock:
    """Return a mock AgentsClient whose file upload returns a FileInfo stub."""
    file_info = MagicMock()
    file_info.id = file_id
    client = MagicMock()
    client.files.upload_and_poll.return_value = file_info
    return client


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


CSV_BYTES = b"col1,col2\n1,2\n3,4"
CSV_B64 = _b64(CSV_BYTES)


# ---------------------------------------------------------------------------
# _agent_has_code_interpreter
# ---------------------------------------------------------------------------


class TestAgentHasCodeInterpreter:
    """Tests for _agent_has_code_interpreter."""

    def test_returns_false_when_tools_is_none(self) -> None:
        assert _agent_has_code_interpreter(_make_agent(tools=None)) is False

    def test_returns_false_when_tools_is_empty(self) -> None:
        assert _agent_has_code_interpreter(_make_agent(tools=[])) is False

    def test_returns_false_when_no_code_interpreter(self) -> None:
        func_tool = MagicMock(spec=FunctionToolDefinition)
        assert _agent_has_code_interpreter(_make_agent(tools=[func_tool])) is False

    def test_returns_true_when_code_interpreter_present(self) -> None:
        ci_tool = MagicMock(spec=CodeInterpreterToolDefinition)
        assert _agent_has_code_interpreter(_make_agent(tools=[ci_tool])) is True

    def test_returns_true_when_mixed_tools_include_code_interpreter(self) -> None:
        ci_tool = MagicMock(spec=CodeInterpreterToolDefinition)
        func_tool = MagicMock(spec=FunctionToolDefinition)
        assert (
            _agent_has_code_interpreter(_make_agent(tools=[func_tool, ci_tool])) is True
        )


# ---------------------------------------------------------------------------
# _upload_file_blocks
# ---------------------------------------------------------------------------


class TestUploadFileBlocks:
    """Tests for _upload_file_blocks."""

    def test_string_content_returns_original_message(self) -> None:
        """String-only messages are returned unchanged with no file IDs."""
        msg = HumanMessage(content="hello")
        client = _make_client()

        result_msg, file_ids = _upload_file_blocks(msg, client)

        assert result_msg is msg
        assert file_ids == []
        client.files.upload_and_poll.assert_not_called()

    def test_no_file_blocks_returns_original_message(self) -> None:
        """Messages with only text blocks produce no uploads."""
        msg = HumanMessage(content=[{"type": "text", "text": "hello"}])
        client = _make_client()

        result_msg, file_ids = _upload_file_blocks(msg, client)

        assert result_msg is msg
        assert file_ids == []
        client.files.upload_and_poll.assert_not_called()

    def test_file_block_is_uploaded(self) -> None:
        """A file block triggers upload_and_poll and returns the file ID."""
        msg = HumanMessage(
            content=[{"type": "file", "mime_type": "text/csv", "base64": CSV_B64}]
        )
        client = _make_client(file_id="file-xyz")

        result_msg, file_ids = _upload_file_blocks(msg, client)

        assert file_ids == ["file-xyz"]
        client.files.upload_and_poll.assert_called_once()

    def test_upload_uses_tuple_form_not_separate_filename_kwarg(self) -> None:
        """upload_and_poll must be called with file=(filename, bytes) tuple.

        The Azure AI Agents server rejects requests that include a top-level
        'filename' property in the JSON body.  Passing the file as a tuple
        embeds the name inside the multipart form data instead.
        """
        msg = HumanMessage(
            content=[{"type": "file", "mime_type": "text/csv", "base64": CSV_B64}]
        )
        client = _make_client(file_id="file-tuple")

        _upload_file_blocks(msg, client)

        actual_call = client.files.upload_and_poll.call_args
        # Should be called with keyword 'file' whose value is a tuple
        file_arg = actual_call.kwargs.get("file")
        assert isinstance(file_arg, tuple), (
            "file must be a (filename, bytes) tuple, not a bare bytes object"
        )
        assert isinstance(file_arg[0], str), "first element of tuple must be filename"
        assert isinstance(file_arg[1], bytes), "second element of tuple must be bytes"
        # 'filename' must NOT appear as a separate keyword argument
        assert "filename" not in actual_call.kwargs, (
            "filename must not be passed as a separate kwarg (server rejects it)"
        )
        # purpose must be set
        assert actual_call.kwargs.get("purpose") == FilePurpose.AGENTS

    def test_file_block_content_matches_original_bytes(self) -> None:
        """The bytes passed to upload_and_poll match the decoded base64 data."""
        msg = HumanMessage(
            content=[{"type": "file", "mime_type": "text/csv", "base64": CSV_B64}]
        )
        client = _make_client()

        _upload_file_blocks(msg, client)

        file_arg = client.files.upload_and_poll.call_args.kwargs["file"]
        assert file_arg[1] == CSV_BYTES

    def test_file_block_stripped_from_returned_message(self) -> None:
        """The file block is removed from the returned message content."""
        msg = HumanMessage(
            content=[
                {"type": "text", "text": "analyze this"},
                {"type": "file", "mime_type": "text/csv", "base64": CSV_B64},
            ]
        )
        client = _make_client()

        result_msg, _ = _upload_file_blocks(msg, client)

        assert result_msg is not msg
        assert len(result_msg.content) == 1  # type: ignore[arg-type]
        assert result_msg.content[0]["type"] == "text"  # type: ignore[index]

    def test_text_blocks_preserved_after_upload(self) -> None:
        """Non-file blocks are kept in the returned message."""
        text_block = {"type": "text", "text": "please analyze"}
        msg = HumanMessage(
            content=[
                text_block,
                {"type": "file", "mime_type": "text/csv", "base64": CSV_B64},
            ]
        )
        client = _make_client()

        result_msg, _ = _upload_file_blocks(msg, client)

        assert result_msg.content == [text_block]  # type: ignore[comparison-overlap]

    def test_message_metadata_preserved(self) -> None:
        """model_copy preserves the original message id and other fields."""
        msg = HumanMessage(
            content=[{"type": "file", "mime_type": "text/csv", "base64": CSV_B64}],
            id="msg-123",
        )
        client = _make_client()

        result_msg, _ = _upload_file_blocks(msg, client)

        assert result_msg.id == "msg-123"

    def test_multiple_file_blocks_all_uploaded(self) -> None:
        """Multiple file blocks produce one upload call each."""
        b64_1 = _b64(b"data1")
        b64_2 = _b64(b"data2")

        file_info_1 = MagicMock()
        file_info_1.id = "file-1"
        file_info_2 = MagicMock()
        file_info_2.id = "file-2"
        client = MagicMock()
        client.files.upload_and_poll.side_effect = [file_info_1, file_info_2]

        msg = HumanMessage(
            content=[
                {"type": "file", "mime_type": "text/plain", "base64": b64_1},
                {"type": "file", "mime_type": "text/plain", "base64": b64_2},
            ]
        )

        result_msg, file_ids = _upload_file_blocks(msg, client)

        assert file_ids == ["file-1", "file-2"]
        assert client.files.upload_and_poll.call_count == 2
        # All file blocks stripped; remaining content is empty list
        assert result_msg.content == []

    def test_extension_derived_from_mime_type(self) -> None:
        """The filename sent to upload_and_poll has the correct extension."""
        msg = HumanMessage(
            content=[
                {"type": "file", "mime_type": "application/pdf", "base64": CSV_B64}
            ]
        )
        client = _make_client()

        _upload_file_blocks(msg, client)

        file_arg = client.files.upload_and_poll.call_args.kwargs["file"]
        filename = file_arg[0]
        assert filename.endswith(".pdf"), f"Expected .pdf extension, got: {filename}"

    def test_invalid_base64_raises_value_error(self) -> None:
        """Malformed base64 data raises ValueError with context."""
        msg = HumanMessage(
            content=[
                {"type": "file", "mime_type": "text/csv", "base64": "!!!not-base64!!!"}
            ]
        )
        client = _make_client()

        with pytest.raises(ValueError, match="Failed to decode base64"):
            _upload_file_blocks(msg, client)

    def test_upload_failure_raises_runtime_error(self) -> None:
        """If upload_and_poll raises, a RuntimeError with context is raised."""
        msg = HumanMessage(
            content=[{"type": "file", "mime_type": "text/csv", "base64": CSV_B64}]
        )
        client = MagicMock()
        client.files.upload_and_poll.side_effect = Exception("network error")

        with pytest.raises(RuntimeError, match="Failed to upload file block"):
            _upload_file_blocks(msg, client)

    def test_file_block_without_base64_not_uploaded(self) -> None:
        """A file block that lacks base64 data is kept as-is and not uploaded."""
        file_block = {"type": "file", "mime_type": "text/csv", "file_id": "existing"}
        msg = HumanMessage(content=[file_block])
        client = _make_client()

        result_msg, file_ids = _upload_file_blocks(msg, client)

        assert file_ids == []
        assert result_msg is msg
        client.files.upload_and_poll.assert_not_called()

    def test_extension_sanitized_against_path_traversal(self) -> None:
        """Path-traversal characters in mime-type are stripped from the filename."""
        msg = HumanMessage(
            content=[
                {
                    "type": "file",
                    "mime_type": "application/../../../etc/passwd",
                    "base64": CSV_B64,
                }
            ]
        )
        client = _make_client()

        _upload_file_blocks(msg, client)

        file_arg = client.files.upload_and_poll.call_args.kwargs["file"]
        filename = file_arg[0]
        # The extension must contain only alphanumeric characters
        ext = filename.rsplit(".", 1)[-1]
        assert ext.isalnum(), f"Extension contains non-alphanumeric characters: {ext!r}"
        assert "/" not in filename
        assert ".." not in filename


# ---------------------------------------------------------------------------
# _get_thread_input_from_state
# ---------------------------------------------------------------------------


class TestGetThreadInputFromState:
    """Tests for the _get_thread_input_from_state helper."""

    def test_returns_last_message(self) -> None:
        """Returns the last message in the messages list."""
        from langchain_azure_ai.agents._v1.prebuilt.declarative import (
            _get_thread_input_from_state,
        )

        msg1 = HumanMessage(content="first")
        msg2 = HumanMessage(content="second")
        state = {"messages": [msg1, msg2]}
        assert _get_thread_input_from_state(state) is msg2  # type: ignore[type-var]

    def test_raises_when_messages_key_missing(self) -> None:
        """Raises ValueError when the state has no 'messages' key."""
        from langchain_azure_ai.agents._v1.prebuilt.declarative import (
            _get_thread_input_from_state,
        )

        with pytest.raises(ValueError, match="messages"):
            _get_thread_input_from_state({"other_key": "value"})  # type: ignore[type-var]

    def test_raises_clear_error_when_messages_empty(self) -> None:
        """Raises ValueError with a descriptive message when messages is empty.

        Regression test for: create_prompt_agent gives "list index out of range" error.
        Previously this produced an unguarded ``messages[-1]`` IndexError.
        """
        import pytest

        from langchain_azure_ai.agents._v1.prebuilt.declarative import (
            _get_thread_input_from_state,
        )

        with pytest.raises(ValueError, match="at least one message"):
            _get_thread_input_from_state({"messages": []})  # type: ignore[type-var]


# ---------------------------------------------------------------------------
# AgentServiceFactory
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:.*azure-ai-agents.*:DeprecationWarning")
class TestAgentServiceFactory:
    """Tests for the v1 AgentServiceFactory."""

    def test_api_version_is_not_shared(self) -> None:
        """The ``api_version`` of a factory isn't used by later factories."""
        from langchain_azure_ai.agents._v1.agent_service import AgentServiceFactory

        AgentServiceFactory(
            project_endpoint="https://test.endpoint.com",
            api_version="2025-05-15-preview",
        )
        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")
        assert "api_version" not in factory.client_kwargs

    def test_client_kwargs_argument_is_not_changed(self) -> None:
        """The ``client_kwargs`` dict passed in is copied, not changed."""
        from langchain_azure_ai.agents._v1.agent_service import AgentServiceFactory

        client_kwargs = {"logging_enable": True}
        factory = AgentServiceFactory(
            project_endpoint="https://test.endpoint.com",
            api_version="2025-05-15-preview",
            client_kwargs=client_kwargs,
        )
        assert client_kwargs == {"logging_enable": True}
        assert factory.client_kwargs == {
            "logging_enable": True,
            "api_version": "2025-05-15-preview",
            "user_agent": "langchain-azure-ai",
        }


# ---------------------------------------------------------------------------
# PromptBasedAgentNode
# ---------------------------------------------------------------------------


def _make_run(status: str, required_action: Any = None) -> MagicMock:
    """Return a mock ThreadRun with the given status."""
    run = MagicMock(spec=ThreadRun)
    run.id = "run-1"
    run.thread_id = "thread-1"
    run.status = status
    run.required_action = required_action
    run.last_error = None
    run.usage = None
    return run


@pytest.mark.filterwarnings("ignore:.*azure-ai-agents.*:DeprecationWarning")
class TestPromptBasedAgentNode:
    """Tests for the v1 PromptBasedAgentNode."""

    @pytest.mark.parametrize("status", ["failed", "cancelled", "expired"])
    def test_new_run_after_tool_output_run_ends(self, status: str) -> None:
        """A run that ends after tool outputs doesn't block the next message."""
        tool_call = RequiredFunctionToolCall(
            id="call-1",
            function=RequiredFunctionToolCallDetails(name="add", arguments="{}"),
        )
        tool_run = _make_run(
            "requires_action",
            SubmitToolOutputsAction(
                submit_tool_outputs=SubmitToolOutputsDetails(tool_calls=[tool_call])
            ),
        )
        new_run = _make_run("completed")
        new_run.id = "run-2"

        client = MagicMock(spec=AgentsClient)
        client.threads = MagicMock()
        client.threads.create.return_value = MagicMock(id="thread-1")
        client.messages = MagicMock()
        thread_message = MagicMock()
        thread_message.text_messages = [MagicMock(**{"text.value": "3"})]
        thread_message.file_path_annotations = []
        thread_message.image_contents = []
        client.messages.list.return_value = [thread_message]
        client.runs = MagicMock()
        client.runs.create.side_effect = [tool_run, new_run]
        client.runs.get.return_value = tool_run

        def submit_tool_outputs(**kwargs: Any) -> None:
            client.runs.get.return_value = _make_run(status)

        client.runs.submit_tool_outputs.side_effect = submit_tool_outputs

        agent = MagicMock(spec=Agent)
        agent.id = "agent-1"
        agent.name = "agent"
        agent.model = "gpt-4.1"
        agent.tools = []
        agent.tool_resources = None
        node = PromptBasedAgentNode(client=client, agent=agent, name="agent")

        node.invoke({"messages": [HumanMessage("Add 1 and 2")]})
        with pytest.raises(RuntimeError, match=status):
            node.invoke({"messages": [ToolMessage("3", tool_call_id="call-1")]})
        result = node.invoke({"messages": [HumanMessage("Try again")]})

        assert client.runs.create.call_count == 2
        assert result["messages"].content == "3"
