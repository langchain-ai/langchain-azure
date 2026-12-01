"""Unit tests for Azure AI Foundry V2 agent classes."""

from typing import Any, Callable, Dict, Optional, Union
from unittest import mock
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from openai import OpenAI
from pydantic import ValidationError

try:
    from langchain_azure_ai.agents._v2.prebuilt.tools import (
        AgentServiceBaseTool as AgentServiceBaseToolV2,
    )
except (ImportError, SyntaxError) as _exc:
    pytest.skip(
        f"azure-ai-projects 2.0.0b4+ is required for V2 agent tests: {_exc}",
        allow_module_level=True,
    )

# ---------------------------------------------------------------------------
# Tests for tools_v2.py
# ---------------------------------------------------------------------------


class TestAgentServiceBaseToolV2:
    """Tests for AgentServiceBaseToolV2 wrapper."""

    def test_wraps_tool(self) -> None:
        """Test that a V2 tool can be wrapped."""
        from azure.ai.projects.models import (
            AutoCodeInterpreterToolParam,
            CodeInterpreterTool,
        )

        tool = CodeInterpreterTool(container=AutoCodeInterpreterToolParam())
        wrapper = AgentServiceBaseToolV2(tool=tool)
        assert wrapper.tool is tool


class TestGetV2ToolDefinitions:
    """Tests for _get_v2_tool_definitions."""

    def test_callable_tool(self) -> None:
        """Test converting a callable to a V2 FunctionTool definition."""
        from langchain_azure_ai.agents._v2.base import (
            _get_v2_tool_definitions,
        )

        def my_func(x: int) -> int:
            """Add one to x."""
            return x + 1

        with patch(
            "langchain_core.utils.function_calling.convert_to_openai_function"
        ) as mock_convert:
            mock_convert.return_value = {
                "name": "my_func",
                "description": "Add one to x.",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                },
            }
            defs = _get_v2_tool_definitions([my_func])
            assert len(defs) == 1
            assert defs[0]["name"] == "my_func"

    def test_agent_service_base_tool_v2(self) -> None:
        """Test that AgentServiceBaseToolV2 is passed through."""
        from azure.ai.projects.models import (
            AutoCodeInterpreterToolParam,
            CodeInterpreterTool,
        )

        from langchain_azure_ai.agents._v2.base import (
            _get_v2_tool_definitions,
        )

        tool = CodeInterpreterTool(container=AutoCodeInterpreterToolParam())
        wrapper = AgentServiceBaseToolV2(tool=tool)
        defs = _get_v2_tool_definitions([wrapper])
        assert len(defs) == 1
        assert defs[0] is tool

    def test_invalid_tool_raises(self) -> None:
        """Test that invalid tool types raise ValueError."""
        from langchain_azure_ai.agents._v2.base import (
            _get_v2_tool_definitions,
        )

        with pytest.raises(ValueError, match="Each tool must be"):
            _get_v2_tool_definitions([42])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# Tests for declarative_v2.py helper functions
# ---------------------------------------------------------------------------


class TestDeclarativeV2Helpers:
    """Tests for helper functions in declarative_v2."""

    def test_function_calls_to_ai_message(self) -> None:
        """Test converting a FunctionToolCallItemResource to AIMessage."""
        from langchain_azure_ai.agents._v2.base import (
            _function_calls_to_ai_message,
        )

        mock_fc = MagicMock()
        mock_fc.call_id = "call_123"
        mock_fc.name = "my_func"
        mock_fc.arguments = '{"x": 42}'

        msg = _function_calls_to_ai_message([mock_fc])
        assert isinstance(msg, AIMessage)
        assert msg.content == ""
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0]["id"] == "call_123"
        assert msg.tool_calls[0]["name"] == "my_func"
        assert msg.tool_calls[0]["args"] == {"x": 42}

    def test_tool_message_to_output(self) -> None:
        """Test converting a ToolMessage to a FunctionCallOutput TypedDict."""
        from openai.types.responses.response_input_item_param import FunctionCallOutput

        from langchain_azure_ai.agents._v2.base import (
            _tool_message_to_output,
        )

        tool_msg = ToolMessage(content="result_value", tool_call_id="call_123")
        output = _tool_message_to_output(tool_msg)
        assert isinstance(output, dict)
        assert output["call_id"] == "call_123"
        assert output["output"] == "result_value"
        assert output["type"] == "function_call_output"
        # Verify it's actually a FunctionCallOutput TypedDict (dict at runtime)
        _ = FunctionCallOutput(**output)  # Should not raise

    def test_content_from_human_message_string(self) -> None:
        """Test converting a string HumanMessage."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(content="hello world")
        result = _content_from_human_message(msg)
        assert result == "hello world"

    def test_content_from_human_message_list_with_text(self) -> None:
        """Test converting a HumanMessage with text blocks."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(content=[{"type": "text", "text": "hello"}])
        result = _content_from_human_message(msg)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_content_from_human_message_unsupported_block(self) -> None:
        """Test that unsupported block types raise ValueError."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(content=[{"type": "video"}])
        with pytest.raises(ValueError, match="Unsupported block type"):
            _content_from_human_message(msg)

    def test_mcp_approvals_to_ai_message(self) -> None:
        """Test converting an MCPApprovalRequestItemResource to AIMessage."""
        from langchain_azure_ai.agents._v2.base import (
            _mcp_approvals_to_ai_message,
        )

        mock_ar = MagicMock()
        mock_ar.id = "approval_req_123"
        mock_ar.server_label = "api-specs"
        mock_ar.name = "read_file"
        mock_ar.arguments = '{"path": "/README.md"}'

        msg = _mcp_approvals_to_ai_message([mock_ar])
        assert isinstance(msg, AIMessage)
        assert msg.content == ""
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0]["id"] == "approval_req_123"
        assert msg.tool_calls[0]["name"] == "mcp_approval_request"
        assert msg.tool_calls[0]["args"]["server_label"] == "api-specs"
        assert msg.tool_calls[0]["args"]["name"] == "read_file"
        assert msg.tool_calls[0]["args"]["arguments"] == '{"path": "/README.md"}'

    def test_approval_message_to_output_json_approve(self) -> None:
        """Test converting ToolMessage with JSON approve=true to McpApprovalResponse."""
        from openai.types.responses.response_input_item_param import McpApprovalResponse

        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        tool_msg = ToolMessage(
            content='{"approve": true}', tool_call_id="approval_req_123"
        )
        output = _approval_message_to_output(tool_msg)
        assert isinstance(output, dict)
        assert output["approval_request_id"] == "approval_req_123"
        assert output["approve"] is True
        assert output["type"] == "mcp_approval_response"
        # Verify it's a valid McpApprovalResponse TypedDict structure
        _ = McpApprovalResponse(**output)  # Should not raise

    def test_approval_message_to_output_json_deny_with_reason(self) -> None:
        """Test converting a ToolMessage with JSON approve=false and reason."""
        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        tool_msg = ToolMessage(
            content='{"approve": false, "reason": "not allowed"}',
            tool_call_id="approval_req_456",
        )
        output = _approval_message_to_output(tool_msg)
        assert output["approval_request_id"] == "approval_req_456"
        assert output["approve"] is False
        assert output["reason"] == "not allowed"

    def test_approval_message_to_output_string_true(self) -> None:
        """Test converting a plain string 'true' ToolMessage."""
        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        tool_msg = ToolMessage(content="true", tool_call_id="approval_req_789")
        output = _approval_message_to_output(tool_msg)
        assert output["approve"] is True

    def test_approval_message_to_output_string_false(self) -> None:
        """Test converting a plain string 'false' ToolMessage."""
        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        tool_msg = ToolMessage(content="false", tool_call_id="approval_req_000")
        output = _approval_message_to_output(tool_msg)
        assert output["approve"] is False

    @pytest.mark.parametrize(
        "content",
        [
            "deny",
            "reject",
            "yes",
            "TRUE",
            "1",
            "",
            "null",
            '{"approved": false}',
            '{"approve": "false"}',
            '{"reason": "not allowed"}',
            '{"approve": false, "reason": 1}',
            '{"approve": true, "reasons": "typo"}',
            [{"approve": False}],
        ],
    )
    def test_approval_message_to_output_rejects_invalid_decision(
        self, content: Union[str, list]
    ) -> None:
        """A decision outside the approval contract raises instead of submitting."""
        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        tool_msg = ToolMessage(content=content, tool_call_id="approval_req_222")
        with pytest.raises(ValidationError):
            _approval_message_to_output(tool_msg)

    @pytest.mark.parametrize(
        ("content", "approve"),
        [
            ('{"approve": true}', True),
            ('{"approve": false, "reason": null}', False),
            ([{"type": "text", "text": '{"approve": false}'}], False),
        ],
    )
    def test_approval_message_to_output_accepts_valid_decision(
        self, content: Union[str, list], approve: bool
    ) -> None:
        """Decisions in the approval contract are submitted as given."""
        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        tool_msg = ToolMessage(content=content, tool_call_id="approval_req_333")
        output = _approval_message_to_output(tool_msg)
        assert output["approve"] is approve

    @staticmethod
    def _mcp_approval_graph() -> Any:
        """Compile a graph that pauses in ``_mcp_approval_node``."""
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, MessagesState, StateGraph

        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            _mcp_approval_node,
        )

        builder = StateGraph(MessagesState)
        builder.add_node("mcp_approval", _mcp_approval_node)
        builder.add_edge(START, "mcp_approval")
        builder.add_edge("mcp_approval", END)
        return builder.compile(checkpointer=InMemorySaver())

    @staticmethod
    def _mcp_approval_request() -> AIMessage:
        from langchain_azure_ai.agents._v2.base import (
            MCP_APPROVAL_REQUEST_TOOL_NAME,
        )

        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "approval_req_444",
                    "name": MCP_APPROVAL_REQUEST_TOOL_NAME,
                    "args": {
                        "server_label": "github",
                        "name": "delete_repo",
                        "arguments": "{}",
                    },
                }
            ],
        )

    @pytest.mark.parametrize(
        ("decision", "approve", "reason"),
        [
            (True, True, None),
            (False, False, None),
            ("true", True, None),
            ("false", False, None),
            ({"approve": True}, True, None),
            ({"approve": False, "reason": "risky"}, False, "risky"),
        ],
    )
    def test_mcp_approval_node_resume_decision(
        self, decision: Any, approve: bool, reason: Optional[str]
    ) -> None:
        """The resume value reaches the approval response as given."""
        from langchain_azure_ai.agents._v2.base import _approval_message_to_output

        graph = self._mcp_approval_graph()
        config = {"configurable": {"thread_id": "t"}}
        graph.invoke({"messages": [self._mcp_approval_request()]}, config)
        result = graph.invoke(Command(resume=decision), config)

        output = _approval_message_to_output(result["messages"][-1])
        assert output["approve"] is approve
        assert output.get("reason") == reason

    def test_mcp_approval_node_approves_echoed_interrupt_value(self) -> None:
        """The Responses host approves by resuming with the interrupt value."""
        from langchain_azure_ai.agents._v2.base import _approval_message_to_output

        graph = self._mcp_approval_graph()
        config = {"configurable": {"thread_id": "t"}}
        paused = graph.invoke({"messages": [self._mcp_approval_request()]}, config)
        (pending,) = paused["__interrupt__"]
        result = graph.invoke(Command(resume=pending.value), config)

        output = _approval_message_to_output(result["messages"][-1])
        assert output["approve"] is True

    @pytest.mark.parametrize(
        "decision",
        [
            "reject",
            "yes",
            "TRUE",
            1,
            {"approved": False},
            {"approve": "false"},
            {"approve": False, "reason": 1},
            [{"approve": False}],
            [],
            [
                {
                    "id": "approval_req_other",
                    "server_label": "github",
                    "tool_name": "delete_repo",
                    "arguments": "{}",
                }
            ],
            [
                {
                    "id": "approval_req_444",
                    "server_label": "github",
                    "tool_name": "delete_repo",
                    "arguments": "{}",
                    "approve": False,
                }
            ],
            (),
            (
                {
                    "id": "approval_req_other",
                    "server_label": "github",
                    "tool_name": "delete_repo",
                    "arguments": "{}",
                },
            ),
            (
                {
                    "id": "approval_req_444",
                    "server_label": "github",
                    "tool_name": "delete_repo",
                    "arguments": "{}",
                    "approve": False,
                },
            ),
        ],
    )
    def test_mcp_approval_node_rejects_invalid_resume_decision(
        self, decision: Any
    ) -> None:
        """An invalid resume raises and leaves the interrupt open for a retry."""
        from langchain_azure_ai.agents._v2.base import _approval_message_to_output

        graph = self._mcp_approval_graph()
        config = {"configurable": {"thread_id": "t"}}
        graph.invoke({"messages": [self._mcp_approval_request()]}, config)

        with pytest.raises(ValidationError):
            graph.invoke(Command(resume=decision), config)
        assert graph.get_state(config).next == ("mcp_approval",)

        result = graph.invoke(Command(resume=False), config)
        assert _approval_message_to_output(result["messages"][-1])["approve"] is False


# ---------------------------------------------------------------------------
# Tests for _AzureAIAgentApiProxyModel
# ---------------------------------------------------------------------------


class TestPromptBasedAgentModelV2:
    """Tests for _AzureAIAgentApiProxyModel."""

    def test_agent_reference_omits_unspecified_version(self) -> None:
        """An unspecified version lets the service resolve the latest version."""
        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        model = _AzureAIAgentApiProxyModel(
            openai_client=MagicMock(spec=OpenAI),
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )

        assert model._build_api_params()["extra_body"]["agent_reference"] == {
            "name": "test-agent",
            "type": "agent_reference",
        }

    def test_completed_response_with_text(self) -> None:
        """Test that a completed response yields AIMessage with text."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_response = MagicMock()
        mock_response.id = "resp_001"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "Hello from the agent"
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = model.invoke([HumanMessage(content="hi")])
        assert isinstance(result, AIMessage)
        assert result.content == "Hello from the agent"

    def test_failed_response_raises(self) -> None:
        """Test that a failed response raises RuntimeError."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_response = MagicMock()
        mock_response.id = "resp_002"
        mock_response.status = "failed"
        mock_response.error = "Something went wrong"

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )
        with pytest.raises(RuntimeError, match="failed"):
            model.invoke([HumanMessage(content="hi")])

    def test_function_call_response(self) -> None:
        """Test that function calls produce AIMessage with tool_calls."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_fc = MagicMock()
        mock_fc.type = "function_call"
        mock_fc.call_id = "call_abc"
        mock_fc.name = "calculator"
        mock_fc.arguments = '{"expr": "2+2"}'

        mock_response = MagicMock()
        mock_response.id = "resp_003"
        mock_response.status = "completed"
        mock_response.output = [mock_fc]
        mock_response.output_text = None
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="compute 2+2",
        )
        result = model.invoke([HumanMessage(content="compute 2+2")])
        assert isinstance(result, AIMessage)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "calculator"

    def test_mcp_approval_request_response(self) -> None:
        """Test that MCP approval requests produce AIMessage with tool_calls."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_ar = MagicMock()
        mock_ar.type = "mcp_approval_request"
        mock_ar.id = "approval_req_xyz"
        mock_ar.server_label = "api-specs"
        mock_ar.name = "read_file"
        mock_ar.arguments = '{"path": "/README.md"}'

        mock_response = MagicMock()
        mock_response.id = "resp_004"
        mock_response.status = "completed"
        mock_response.output = [mock_ar]
        mock_response.output_text = None
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="summarize specs",
        )
        result = model.invoke([HumanMessage(content="summarize specs")])
        assert isinstance(result, AIMessage)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "mcp_approval_request"
        assert result.tool_calls[0]["id"] == "approval_req_xyz"
        assert result.tool_calls[0]["args"]["server_label"] == "api-specs"
        assert result.tool_calls[0]["args"]["name"] == "read_file"

        # Verify the model tracks pending approvals
        assert len(model.pending_mcp_approvals) == 1
        assert len(model.pending_function_calls) == 0

    def test_multiple_function_calls_response(self) -> None:
        """Test that all function calls are returned in one AIMessage."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_fc1 = MagicMock()
        mock_fc1.type = "function_call"
        mock_fc1.call_id = "call_1"
        mock_fc1.name = "tool_a"
        mock_fc1.arguments = '{"x": 1}'

        mock_fc2 = MagicMock()
        mock_fc2.type = "function_call"
        mock_fc2.call_id = "call_2"
        mock_fc2.name = "tool_b"
        mock_fc2.arguments = '{"y": 2}'

        mock_response = MagicMock()
        mock_response.id = "resp_multi_fc"
        mock_response.status = "completed"
        mock_response.output = [mock_fc1, mock_fc2]
        mock_response.output_text = None
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="do both",
        )
        result = model.invoke([HumanMessage(content="do both")])
        assert isinstance(result, AIMessage)
        assert [tc["id"] for tc in result.tool_calls] == ["call_1", "call_2"]
        assert [tc["name"] for tc in result.tool_calls] == ["tool_a", "tool_b"]
        assert [tc["args"] for tc in result.tool_calls] == [{"x": 1}, {"y": 2}]
        assert model.pending_function_calls == [mock_fc1, mock_fc2]

    def test_multiple_mcp_approval_requests_response(self) -> None:
        """Test that all MCP approval requests are returned in one AIMessage."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_ar1 = MagicMock()
        mock_ar1.type = "mcp_approval_request"
        mock_ar1.id = "approval_req_1"
        mock_ar1.server_label = "api-specs"
        mock_ar1.name = "read_file"
        mock_ar1.arguments = '{"path": "/README.md"}'

        mock_ar2 = MagicMock()
        mock_ar2.type = "mcp_approval_request"
        mock_ar2.id = "approval_req_2"
        mock_ar2.server_label = "api-specs"
        mock_ar2.name = "list_files"
        mock_ar2.arguments = "{}"

        mock_response = MagicMock()
        mock_response.id = "resp_multi_ar"
        mock_response.status = "completed"
        mock_response.output = [mock_ar1, mock_ar2]
        mock_response.output_text = None
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="summarize specs",
        )
        result = model.invoke([HumanMessage(content="summarize specs")])
        assert isinstance(result, AIMessage)
        assert [tc["id"] for tc in result.tool_calls] == [
            "approval_req_1",
            "approval_req_2",
        ]
        assert [tc["args"]["name"] for tc in result.tool_calls] == [
            "read_file",
            "list_files",
        ]
        assert model.pending_mcp_approvals == [mock_ar1, mock_ar2]


# ---------------------------------------------------------------------------
# Tests for _AzureAIAgentApiProxyModel._stream
# ---------------------------------------------------------------------------


class TestPromptBasedAgentModelV2Streaming:
    """Tests for ``_AzureAIAgentApiProxyModel._stream``."""

    def _make_text_event(self, delta: str) -> MagicMock:
        """Return a mock streaming event for a text delta."""
        event = MagicMock()
        event.type = "response.output_text.delta"
        event.delta = delta
        return event

    def _make_stream_ctx(
        self,
        events: list,
        final_response: MagicMock,
        final_type: str = "response.completed",
    ) -> MagicMock:
        """Build a mock ``responses.create(stream=True)`` context manager."""
        stream_obj = MagicMock()
        completed_event = MagicMock()
        completed_event.type = final_type
        completed_event.response = final_response
        stream_obj.__iter__ = MagicMock(return_value=iter(events + [completed_event]))
        ctx = MagicMock()
        ctx.__enter__ = MagicMock(return_value=stream_obj)
        ctx.__exit__ = MagicMock(return_value=False)
        return ctx

    def test_stream_text_response(self) -> None:
        """Text deltas are yielded as ChatGenerationChunk objects."""
        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        final_response = MagicMock()
        final_response.id = "resp_stream_001"
        final_response.status = "completed"
        final_response.output = []
        final_response.output_text = None
        final_response.usage = None

        events = [
            self._make_text_event("Hello"),
            self._make_text_event(" world"),
        ]
        ctx = self._make_stream_ctx(events, final_response)

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )

        chunks = list(model.stream([HumanMessage(content="hi")]))
        text = "".join(c.content for c in chunks if isinstance(c.content, str))
        assert text == "Hello world"
        assert model.response_id == "resp_stream_001"
        assert model.pending_function_calls == []
        assert model.pending_mcp_approvals == []

    def test_stream_populates_response_id(self) -> None:
        """``response_id`` is populated from the final streaming response."""
        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        final_response = MagicMock()
        final_response.id = "resp_id_xyz"
        final_response.status = "completed"
        final_response.output = []
        final_response.output_text = None
        final_response.usage = None

        ctx = self._make_stream_ctx([], final_response)
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )
        list(model._stream([HumanMessage(content="hi")]))
        assert model.response_id == "resp_id_xyz"

    def test_stream_failed_response_raises(self) -> None:
        """A failed response raises ``RuntimeError`` during streaming."""
        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        final_response = MagicMock()
        final_response.id = "resp_fail"
        final_response.status = "failed"
        final_response.error = "Something went wrong"
        final_response.output = []

        ctx = self._make_stream_ctx([], final_response)
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )
        with pytest.raises(RuntimeError, match="failed"):
            list(model.stream([HumanMessage(content="hi")]))

    @pytest.mark.parametrize("deltas", [[], ["Hel", "lo"]])
    def test_stream_incomplete_response(self, deltas: list) -> None:
        """A stream that ends with ``response.incomplete`` is handled."""
        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        final_response = MagicMock()
        final_response.id = "resp_incomplete"
        final_response.status = "incomplete"
        final_response.output = []
        final_response.output_text = "".join(deltas)
        final_response.usage = None

        events = [self._make_text_event(d) for d in deltas]
        ctx = self._make_stream_ctx(
            events, final_response, final_type="response.incomplete"
        )
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )
        chunks = list(model.stream([HumanMessage(content="hi")]))
        assert "".join(str(c.content) for c in chunks) == "".join(deltas)
        assert model.response_id == "resp_incomplete"

    def test_stream_function_call_response(self) -> None:
        """Function calls are yielded as ChatGenerationChunk with tool-call chunks."""
        from langchain_core.outputs import ChatGenerationChunk

        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        mock_fc = MagicMock()
        mock_fc.type = "function_call"
        mock_fc.call_id = "call_stream_abc"
        mock_fc.name = "calculator"
        mock_fc.arguments = '{"expr": "2+2"}'

        final_response = MagicMock()
        final_response.id = "resp_fc_stream"
        final_response.status = "completed"
        final_response.output = [mock_fc]
        final_response.output_text = None
        final_response.usage = None

        ctx = self._make_stream_ctx([], final_response)
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="compute 2+2",
        )
        # Use _stream directly to inspect raw chunks without LangChain wrappers.
        chunks = list(model._stream([HumanMessage(content="compute 2+2")]))

        assert len(chunks) == 1
        assert isinstance(chunks[0], ChatGenerationChunk)
        tc_chunks = chunks[0].message.tool_call_chunks  # type: ignore[attr-defined]
        assert len(tc_chunks) == 1
        assert tc_chunks[0]["name"] == "calculator"
        assert tc_chunks[0]["id"] == "call_stream_abc"
        assert model.pending_function_calls == [mock_fc]

    def test_stream_multiple_function_calls(self) -> None:
        """Multiple function calls are all included in one tool-call chunk."""
        from langchain_core.outputs import ChatGenerationChunk

        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        mock_fc1 = MagicMock()
        mock_fc1.type = "function_call"
        mock_fc1.call_id = "call_1"
        mock_fc1.name = "tool_a"
        mock_fc1.arguments = '{"x": 1}'

        mock_fc2 = MagicMock()
        mock_fc2.type = "function_call"
        mock_fc2.call_id = "call_2"
        mock_fc2.name = "tool_b"
        mock_fc2.arguments = '{"y": 2}'

        final_response = MagicMock()
        final_response.id = "resp_multi_fc"
        final_response.status = "completed"
        final_response.output = [mock_fc1, mock_fc2]
        final_response.output_text = None
        final_response.usage = None

        ctx = self._make_stream_ctx([], final_response)
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="do both",
        )
        # Use _stream directly to inspect raw chunks without LangChain wrappers.
        chunks = list(model._stream([HumanMessage(content="do both")]))

        assert len(chunks) == 1
        assert isinstance(chunks[0], ChatGenerationChunk)
        tc_chunks = chunks[0].message.tool_call_chunks  # type: ignore[attr-defined]
        assert len(tc_chunks) == 2
        names = {tc["name"] for tc in tc_chunks}
        assert names == {"tool_a", "tool_b"}

    def test_stream_mcp_approval_request(self) -> None:
        """MCP approval requests are yielded as a tool-call chunk."""
        from langchain_core.outputs import ChatGenerationChunk

        from langchain_azure_ai.agents._v2.base import (
            MCP_APPROVAL_REQUEST_TOOL_NAME,
            _AzureAIAgentApiProxyModel,
        )

        mock_ar = MagicMock()
        mock_ar.type = "mcp_approval_request"
        mock_ar.id = "approval_stream_xyz"
        mock_ar.server_label = "api-specs"
        mock_ar.name = "read_file"
        mock_ar.arguments = '{"path": "/README.md"}'

        final_response = MagicMock()
        final_response.id = "resp_mcp_stream"
        final_response.status = "completed"
        final_response.output = [mock_ar]
        final_response.output_text = None
        final_response.usage = None

        ctx = self._make_stream_ctx([], final_response)
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="summarize",
        )
        # Use _stream directly to inspect raw chunks without LangChain wrappers.
        chunks = list(model._stream([HumanMessage(content="summarize")]))

        assert len(chunks) == 1
        assert isinstance(chunks[0], ChatGenerationChunk)
        tc_chunks = chunks[0].message.tool_call_chunks  # type: ignore[attr-defined]
        assert len(tc_chunks) == 1
        assert tc_chunks[0]["name"] == MCP_APPROVAL_REQUEST_TOOL_NAME
        assert tc_chunks[0]["id"] == "approval_stream_xyz"
        assert model.pending_mcp_approvals == [mock_ar]
        assert model.pending_function_calls == []

    def test_stream_calls_on_llm_new_token_callback(self) -> None:
        """``on_llm_new_token`` is called for each text delta."""
        from langchain_core.callbacks import CallbackManagerForLLMRun

        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        final_response = MagicMock()
        final_response.id = "resp_cb"
        final_response.status = "completed"
        final_response.output = []
        final_response.output_text = None
        final_response.usage = None

        events = [self._make_text_event("tok1"), self._make_text_event("tok2")]
        ctx = self._make_stream_ctx(events, final_response)

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )

        mock_run_manager = MagicMock(spec=CallbackManagerForLLMRun)
        # Call _stream directly to inject the run_manager
        list(model._stream([HumanMessage(content="hi")], run_manager=mock_run_manager))

        assert mock_run_manager.on_llm_new_token.call_count == 2
        calls = [c.args[0] for c in mock_run_manager.on_llm_new_token.call_args_list]
        assert calls == ["tok1", "tok2"]

    def test_stream_uses_create_with_stream_true(self) -> None:
        """``responses.create(stream=True)`` is used for streaming."""
        from langchain_azure_ai.agents._v2.base import _AzureAIAgentApiProxyModel

        final_response = MagicMock()
        final_response.id = "resp_ep"
        final_response.status = "completed"
        final_response.output = []
        final_response.output_text = None
        final_response.usage = None

        ctx = self._make_stream_ctx([], final_response)
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = ctx

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            agent_version="v1",
            model_name="gpt-4.1",
            input_items="hi",
            conversation_id="conv_123",
        )
        list(model._stream([HumanMessage(content="hi")]))

        mock_openai.responses.create.assert_called_once()
        call_kwargs = mock_openai.responses.create.call_args.kwargs
        assert call_kwargs.get("stream") is True
        assert call_kwargs["conversation"] == "conv_123"
        assert call_kwargs["extra_body"]["agent_reference"] == {
            "name": "test-agent",
            "type": "agent_reference",
            "version": "v1",
        }
        # Streaming-only helper must NOT be called separately
        mock_openai.responses.stream.assert_not_called()


# ---------------------------------------------------------------------------
# Tests for AgentServiceFactory
# ---------------------------------------------------------------------------


class TestAgentServiceFactory:
    """Tests for AgentServiceFactory."""

    def test_validate_environment_from_env(self) -> None:
        """Test environment variable validation."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        with mock.patch.dict(
            "os.environ",
            {"AZURE_AI_PROJECT_ENDPOINT": "https://test.endpoint.com"},
        ):
            factory = AgentServiceFactory()
            assert factory.project_endpoint == "https://test.endpoint.com"

    def test_validate_environment_from_param(self) -> None:
        """Test explicit parameter takes priority."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        factory = AgentServiceFactory(project_endpoint="https://explicit.endpoint.com")
        assert factory.project_endpoint == "https://explicit.endpoint.com"

    def test_api_version_is_not_shared(self) -> None:
        """The ``api_version`` of a factory isn't used by later factories."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        AgentServiceFactory(
            project_endpoint="https://test.endpoint.com",
            api_version="2025-05-15-preview",
        )
        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")
        assert "api_version" not in factory.client_kwargs

    def test_client_kwargs_argument_is_not_changed(self) -> None:
        """The ``client_kwargs`` dict passed in is copied, not changed."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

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

    def test_get_agents_id_from_graph(self) -> None:
        """Test extraction of agent IDs from graph metadata."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")

        mock_graph = MagicMock(spec_set=["nodes"])
        mock_node = MagicMock()
        mock_node.metadata = {"agent_id": "my-agent:v1"}
        mock_graph.nodes = {"foundryAgent": mock_node}

        ids = factory.get_agents_id_from_graph(mock_graph)
        assert ids == {"my-agent:v1"}

    def test_create_prompt_agent_node_non_string_instructions_raises(
        self,
    ) -> None:
        """Test that non-string instructions raise ValueError."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")

        with pytest.raises(ValueError, match="Only string instructions"):
            factory.create_prompt_agent_node(
                name="test",
                model="gpt-4.1",
                instructions=None,
            )


# ---------------------------------------------------------------------------
# Additional coverage for declarative_v2.py helper functions
# ---------------------------------------------------------------------------


class TestDeclarativeV2HelpersAdditional:
    """Additional tests for helper functions in declarative_v2."""

    def test_tool_message_to_output_non_string_content(self) -> None:
        """Test converting a ToolMessage with non-string content (JSON)."""
        from langchain_azure_ai.agents._v2.base import (
            _tool_message_to_output,
        )

        # ToolMessage serializes dict content to its str() representation,
        # but _tool_message_to_output should json.dumps() it.
        tool_msg = ToolMessage(
            content=[{"type": "text", "text": "result value"}],
            tool_call_id="call_456",
        )
        output = _tool_message_to_output(tool_msg)
        assert output["call_id"] == "call_456"
        # Non-string content gets json.dumps'd
        assert "result value" in output["output"]

    def test_content_from_human_message_list_with_plain_string(self) -> None:
        """Test converting a HumanMessage with a plain string in list."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(content=["hello world"])
        result = _content_from_human_message(msg)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_content_from_human_message_image_url_block(self) -> None:
        """Test converting a HumanMessage with an image_url block."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(
            content=[
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image.png"},
                }
            ]
        )
        result = _content_from_human_message(msg)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_content_from_human_message_image_base64_block(self) -> None:
        """Test converting a HumanMessage with a base64 image block."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(
            content=[
                {
                    "type": "image",
                    "source_type": "base64",
                    "mime_type": "image/png",
                    "data": "iVBORw0KGgo=",
                }
            ]
        )
        result = _content_from_human_message(msg)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_content_from_human_message_image_url_source_block(self) -> None:
        """Test converting a HumanMessage with an image url source block."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(
            content=[
                {
                    "type": "image",
                    "source_type": "url",
                    "url": "https://example.com/photo.jpg",
                }
            ]
        )
        result = _content_from_human_message(msg)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_content_from_human_message_image_unsupported_source(self) -> None:
        """Test that unsupported image source types raise ValueError."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(content=[{"type": "image", "source_type": "file"}])
        with pytest.raises(ValueError, match="base64.*url"):
            _content_from_human_message(msg)

    def test_content_from_human_message_unexpected_block_type(self) -> None:
        """Test that unexpected block types in list raise ValueError."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        # HumanMessage validates content, so we use a mock to bypass Pydantic
        mock_msg = MagicMock(spec=HumanMessage)
        mock_msg.content = [123]
        with pytest.raises(ValueError, match="Unexpected block type"):
            _content_from_human_message(mock_msg)

    def test_content_from_human_message_non_string_non_list(self) -> None:
        """Test that non-string, non-list content raises ValueError."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        # HumanMessage validates content, so we use a mock to bypass Pydantic
        mock_msg = MagicMock(spec=HumanMessage)
        mock_msg.content = 42
        with pytest.raises(ValueError, match="string or a list"):
            _content_from_human_message(mock_msg)

    def test_content_from_human_message_file_block_inlined(self) -> None:
        """Test that file blocks with base64 data are inlined as images."""
        from openai.types.responses import ResponseInputImageContent

        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        b64 = "aGVsbG8="  # base64 for "hello"
        msg = HumanMessage(
            content=[
                {"type": "file", "mime_type": "image/png", "base64": b64},
                {"type": "text", "text": "Describe this image."},
            ]
        )
        result = _content_from_human_message(msg)
        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], ResponseInputImageContent)
        assert result[0].image_url == f"data:image/png;base64,{b64}"

    def test_content_from_human_message_file_block_no_data_skipped(self) -> None:
        """Test that file blocks without base64/data are skipped with warning."""
        from langchain_azure_ai.agents._v2.base import (
            _content_from_human_message,
        )

        msg = HumanMessage(
            content=[
                {"type": "file", "mime_type": "application/pdf"},
                {"type": "text", "text": "Parse this."},
            ]
        )
        result = _content_from_human_message(msg)
        assert isinstance(result, list)
        # Only the text block should remain
        assert len(result) == 1

    def test_approval_message_to_output_dict_content(self) -> None:
        """Test converting a ToolMessage with dict content via dict branch."""
        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        # ToolMessage may serialize dict content to string, so we use a mock
        # to test the dict-content branch directly
        mock_msg = MagicMock(spec=ToolMessage)
        mock_msg.content = {"approve": False, "reason": "risky"}
        mock_msg.tool_call_id = "approval_req_dict"

        output = _approval_message_to_output(mock_msg)
        assert output["approval_request_id"] == "approval_req_dict"
        assert output["approve"] is False
        assert output["reason"] == "risky"

    def test_approval_message_to_output_list_content(self) -> None:
        """Test converting a ToolMessage with list content."""
        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        tool_msg = ToolMessage(
            content=[{"type": "text", "text": "false"}],  # type: ignore[arg-type]
            tool_call_id="approval_req_list",
        )
        output = _approval_message_to_output(tool_msg)
        assert output["approval_request_id"] == "approval_req_list"
        assert output["approve"] is False

    def test_approval_message_to_output_list_approve(self) -> None:
        """Test converting a ToolMessage with list content approving."""
        from langchain_azure_ai.agents._v2.base import (
            _approval_message_to_output,
        )

        tool_msg = ToolMessage(
            content=[{"type": "text", "text": "true"}],  # type: ignore[arg-type]
            tool_call_id="approval_req_list2",
        )
        output = _approval_message_to_output(tool_msg)
        assert output["approve"] is True


# ---------------------------------------------------------------------------
# Additional coverage for _AzureAIAgentApiProxyModel
# ---------------------------------------------------------------------------


class TestPromptBasedAgentModelV2Additional:
    """Additional tests for _AzureAIAgentApiProxyModel."""

    def test_usage_tracking(self) -> None:
        """Test that token usage is tracked in llm_output."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_usage = MagicMock()
        mock_usage.total_tokens = 150

        mock_response = MagicMock()
        mock_response.id = "resp_u01"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "Some text"
        mock_response.usage = mock_usage

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = model._generate([HumanMessage(content="hi")])
        assert result.llm_output is not None
        assert result.llm_output["token_usage"] == 150
        assert result.llm_output["model"] == "gpt-4.1"

    def test_empty_output_no_text(self) -> None:
        """Test that empty output with no text produces an empty message."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_response = MagicMock()
        mock_response.id = "resp_u02"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = None
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = model._generate([HumanMessage(content="hi")])
        assert len(result.generations) == 1
        assert result.generations[0].message.content == ""
        assert result.generations[0].message.name == "test-agent"

    def test_response_without_status(self) -> None:
        """Test response object without status attribute."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_response = MagicMock(spec=["id", "output", "output_text", "usage"])
        mock_response.id = "resp_u03"
        mock_response.output = []
        mock_response.output_text = "Works without status"
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test-agent",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = model.invoke([HumanMessage(content="hi")])
        assert isinstance(result, AIMessage)
        assert result.content == "Works without status"


class TestCodeInterpreterFileDownload:
    """Tests for downloading code-interpreter generated files."""

    @staticmethod
    def _make_annotation(container_id: str, file_id: str, filename: str) -> MagicMock:
        """Create a mock ``container_file_citation`` annotation."""
        ann = MagicMock()
        ann.type = "container_file_citation"
        ann.container_id = container_id
        ann.file_id = file_id
        ann.filename = filename
        ann.start_index = 0
        ann.end_index = 10
        return ann

    @staticmethod
    def _make_message_item(annotations: list, text: str = "some text") -> MagicMock:
        """Create a mock MESSAGE output item with annotations."""
        text_part = MagicMock()
        text_part.type = "output_text"
        text_part.text = text
        text_part.annotations = annotations

        msg_item = MagicMock()
        msg_item.type = "message"
        msg_item.content = [text_part]
        return msg_item

    def test_image_via_annotation(self) -> None:
        """An image annotation produces an image content block."""
        import base64

        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        ann = self._make_annotation("cntr_a", "fid_img", "chart.png")
        msg_item = self._make_message_item([ann])

        mock_response = MagicMock()
        mock_response.id = "resp_ci01"
        mock_response.status = "completed"
        mock_response.output = [msg_item]
        mock_response.output_text = "Here is the chart."
        mock_response.usage = None

        raw_image = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response
        mock_binary = MagicMock()
        mock_binary.read.return_value = raw_image
        mock_openai.containers.files.content.retrieve.return_value = mock_binary

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="chart",
        )
        result = model.invoke([HumanMessage(content="chart")])

        assert isinstance(result.content, list)
        assert len(result.content) == 2
        assert result.content[0] == "Here is the chart."

        img = result.content[1]
        assert img["type"] == "image"  # type: ignore[index]
        assert img["mime_type"] == "image/png"  # type: ignore[index]
        assert img["base64"] == base64.b64encode(raw_image).decode("utf-8")  # type: ignore[index]

        # Download uses file_id directly — no container listing needed.
        mock_openai.containers.files.content.retrieve.assert_called_once_with(
            file_id="fid_img", container_id="cntr_a"
        )
        mock_openai.containers.files.list.assert_not_called()

    def test_non_image_file_via_annotation(self) -> None:
        """A CSV annotation produces a file content block."""
        import base64

        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        ann = self._make_annotation("cntr_csv", "fid_csv", "report.csv")
        msg_item = self._make_message_item([ann])

        mock_response = MagicMock()
        mock_response.id = "resp_ci02"
        mock_response.status = "completed"
        mock_response.output = [msg_item]
        mock_response.output_text = "Here is the export."
        mock_response.usage = None

        csv_bytes = b"col1,col2\n1,2\n"
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response
        mock_binary = MagicMock()
        mock_binary.read.return_value = csv_bytes
        mock_openai.containers.files.content.retrieve.return_value = mock_binary

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="export",
        )
        with patch(
            "langchain_azure_ai.agents._v2.base.get_mime_from_path",
            return_value="text/csv",
        ):
            result = model.invoke([HumanMessage(content="export")])

        assert isinstance(result.content, list)
        assert len(result.content) == 2

        block = result.content[1]
        assert block["type"] == "file"  # type: ignore[index]
        assert block["mime_type"] == "text/csv"  # type: ignore[index]
        assert block["filename"] == "report.csv"  # type: ignore[index]
        assert block["data"] == base64.b64encode(csv_bytes).decode("utf-8")  # type: ignore[index]
        mock_openai.containers.files.list.assert_not_called()

    def test_multiple_annotations_different_types(self) -> None:
        """Image + file annotations from the same message both download."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        ann_img = self._make_annotation("cntr_m", "fid_img", "plot.png")
        ann_csv = self._make_annotation("cntr_m", "fid_csv", "data.xlsx")
        msg_item = self._make_message_item([ann_img, ann_csv])

        mock_response = MagicMock()
        mock_response.id = "resp_ci03"
        mock_response.status = "completed"
        mock_response.output = [msg_item]
        mock_response.output_text = "Chart and data."
        mock_response.usage = None

        img_bytes = b"\x89PNG" + b"\x00" * 50
        xlsx_bytes = b"PK\x03\x04" + b"\x00" * 50

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        def _retrieve(file_id: str, container_id: str) -> MagicMock:
            resp = MagicMock()
            resp.read.return_value = img_bytes if file_id == "fid_img" else xlsx_bytes
            return resp

        mock_openai.containers.files.content.retrieve.side_effect = _retrieve

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="go",
        )
        result = model.invoke([HumanMessage(content="go")])

        assert isinstance(result.content, list)
        assert len(result.content) == 3
        types = {b["type"] for b in result.content[1:]}  # type: ignore[index]
        assert types == {"image", "file"}
        mock_openai.containers.files.list.assert_not_called()

    def test_duplicate_annotation_downloaded_once(self) -> None:
        """The same file_id appearing twice only downloads once."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        ann1 = self._make_annotation("cntr_d", "fid_dup", "img.png")
        ann2 = self._make_annotation("cntr_d", "fid_dup", "img.png")
        msg_item = self._make_message_item([ann1, ann2])

        mock_response = MagicMock()
        mock_response.id = "resp_ci04"
        mock_response.status = "completed"
        mock_response.output = [msg_item]
        mock_response.output_text = "Two refs same file."
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response
        mock_binary = MagicMock()
        mock_binary.read.return_value = b"\x89PNG" + b"\x00" * 10
        mock_openai.containers.files.content.retrieve.return_value = mock_binary

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = model.invoke([HumanMessage(content="hi")])

        assert isinstance(result.content, list)
        # text + 1 image (not 2)
        assert len(result.content) == 2
        mock_openai.containers.files.content.retrieve.assert_called_once()

    def test_no_files_returns_plain_text(self) -> None:
        """When no annotations/images exist, output is a plain string."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_response = MagicMock()
        mock_response.id = "resp_ci05"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "No files here"
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = model.invoke([HumanMessage(content="hi")])
        assert isinstance(result, AIMessage)
        assert result.content == "No files here"

    def test_no_container_annotations_skips_download(self) -> None:
        """When openai_client is None, _download_code_interpreter_files returns []."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        ann = self._make_annotation("cntr_x", "fid_x", "chart.png")
        msg_item = self._make_message_item([ann])

        mock_response = MagicMock()
        mock_response.id = "resp_ci06"
        mock_response.status = "completed"
        mock_response.output = [msg_item]
        mock_response.output_text = "Chart rendered"
        mock_response.usage = None

        # Construct a proxy with openai_client=None to exercise the
        # early-return guard in _download_code_interpreter_files.
        proxy = _AzureAIAgentApiProxyModel.model_construct(
            openai_client=None,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = proxy._download_code_interpreter_files(mock_response)
        assert result == []


# ---------------------------------------------------------------------------
# Tests for image generation extraction
# ---------------------------------------------------------------------------


class TestImageGenerationExtraction:
    """Tests for _extract_image_generation_results in _AzureAIAgentApiProxyModel."""

    def test_image_generation_result_included(self) -> None:
        """IMAGE_GENERATION_CALL items produce image content blocks."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        img_item = MagicMock()
        img_item.type = "image_generation_call"
        img_item.result = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfF"
            "cSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )

        mock_response = MagicMock()
        mock_response.id = "resp_ig01"
        mock_response.status = "completed"
        mock_response.output = [img_item]
        mock_response.output_text = "Here is your image."
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="generate image",
        )
        result = model.invoke([HumanMessage(content="generate image")])

        assert isinstance(result.content, list)
        assert len(result.content) == 2
        assert result.content[0] == "Here is your image."
        assert result.content[1]["type"] == "image"  # type: ignore[index]
        assert result.content[1]["mime_type"] == "image/png"  # type: ignore[index]
        assert result.content[1]["base64"] == img_item.result  # type: ignore[index]

    def test_multiple_image_generation_results(self) -> None:
        """Multiple IMAGE_GENERATION_CALL items produce multiple blocks."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        img1 = MagicMock()
        img1.type = "image_generation_call"
        img1.result = "base64data1"

        img2 = MagicMock()
        img2.type = "image_generation_call"
        img2.result = "base64data2"

        mock_response = MagicMock()
        mock_response.id = "resp_ig02"
        mock_response.status = "completed"
        mock_response.output = [img1, img2]
        mock_response.output_text = "Two images."
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="generate",
        )
        result = model.invoke([HumanMessage(content="generate")])

        assert isinstance(result.content, list)
        assert len(result.content) == 3
        assert result.content[1]["base64"] == "base64data1"  # type: ignore[index]
        assert result.content[2]["base64"] == "base64data2"  # type: ignore[index]

    def test_image_generation_empty_result_skipped(self) -> None:
        """IMAGE_GENERATION_CALL items with no result are skipped."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        img_item = MagicMock()
        img_item.type = "image_generation_call"
        img_item.result = None

        mock_response = MagicMock()
        mock_response.id = "resp_ig03"
        mock_response.status = "completed"
        mock_response.output = [img_item]
        mock_response.output_text = "No image generated."
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="generate",
        )
        result = model.invoke([HumanMessage(content="generate")])

        # Only text, no image blocks.
        assert result.content == "No image generated."

    def test_image_generation_with_code_interpreter(self) -> None:
        """Image generation and code interpreter files coexist."""
        import base64

        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        img_item = MagicMock()
        img_item.type = "image_generation_call"
        img_item.result = "genimage_b64"

        # A message with a container_file_citation annotation
        annotation = MagicMock()
        annotation.type = "container_file_citation"
        annotation.container_id = "cntr_1"
        annotation.file_id = "fid_1"
        annotation.filename = "output.csv"

        text_part = MagicMock()
        text_part.text = "Here are results."
        text_part.annotations = [annotation]

        msg_item = MagicMock()
        msg_item.type = "message"
        msg_item.content = [text_part]

        mock_response = MagicMock()
        mock_response.id = "resp_ig04"
        mock_response.status = "completed"
        mock_response.output = [msg_item, img_item]
        mock_response.output_text = "Here are results."
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response
        raw = b"csv,data,here"
        mock_binary = MagicMock()
        mock_binary.read.return_value = raw
        mock_openai.containers.files.content.retrieve.return_value = mock_binary

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = model.invoke([HumanMessage(content="hi")])

        assert isinstance(result.content, list)
        # text + file from code interpreter + image from generation
        assert len(result.content) == 3
        assert result.content[0] == "Here are results."
        # Code interpreter file
        assert result.content[1]["type"] == "file"  # type: ignore[index]
        assert result.content[1]["data"] == base64.b64encode(raw).decode("utf-8")  # type: ignore[index]
        # Image generation
        assert result.content[2]["type"] == "image"  # type: ignore[index]
        assert result.content[2]["base64"] == "genimage_b64"  # type: ignore[index]

    def test_no_image_generation_items(self) -> None:
        """When no IMAGE_GENERATION_CALL items exist, no extra blocks."""
        from langchain_azure_ai.agents._v2.base import (
            _AzureAIAgentApiProxyModel,
        )

        mock_response = MagicMock()
        mock_response.id = "resp_ig05"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "Just text."
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response

        model = _AzureAIAgentApiProxyModel(
            openai_client=mock_openai,
            agent_name="test",
            model_name="gpt-4.1",
            input_items="hi",
        )
        result = model.invoke([HumanMessage(content="hi")])
        assert result.content == "Just text."


# ---------------------------------------------------------------------------
# Tests for external_tools_condition
# ---------------------------------------------------------------------------


class TestExternalToolsCondition:
    """Tests for external_tools_condition routing function."""

    def test_routes_to_tools_with_tool_calls(self) -> None:
        """Test that messages with tool_calls route to 'tools'."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            external_tools_condition,
        )

        ai_msg = AIMessage(
            content="",
            tool_calls=[{"id": "call_1", "name": "add", "args": {"a": 1}}],
        )
        state = {"messages": [HumanMessage(content="hi"), ai_msg]}
        assert external_tools_condition(state) == "tools"  # type: ignore[arg-type]

    def test_routes_to_end_without_tool_calls(self) -> None:
        """Test that messages without tool_calls route to '__end__'."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            external_tools_condition,
        )

        ai_msg = AIMessage(content="The answer is 42")
        state = {"messages": [HumanMessage(content="hi"), ai_msg]}
        assert external_tools_condition(state) == "__end__"  # type: ignore[arg-type]

    def test_routes_to_end_with_empty_tool_calls(self) -> None:
        """Test that messages with empty tool_calls route to '__end__'."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            external_tools_condition,
        )

        ai_msg = AIMessage(content="Done", tool_calls=[])
        state = {"messages": [HumanMessage(content="hi"), ai_msg]}
        assert external_tools_condition(state) == "__end__"  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Tests for ResponsesAgentNode (_func, delete, properties)
# ---------------------------------------------------------------------------


class TestResponsesAgentNode:
    """Tests for ResponsesAgentNode core execution logic."""

    def test_init_only_pins_an_explicit_version(self) -> None:
        """Latest remains dynamic while an explicit version is pinned."""
        from langchain_azure_ai.agents._v2.base import ResponsesAgentNode

        latest = MagicMock(name="latest")
        latest.name = "test-agent"
        latest.version = "v2"
        explicit = MagicMock(name="explicit")
        explicit.name = "test-agent"
        explicit.version = "v1"
        client = MagicMock()
        client.agents.get.return_value.versions = {"latest": latest}
        client.agents.get_version.return_value = explicit

        latest_node = ResponsesAgentNode(client, "test-agent")
        explicit_node = ResponsesAgentNode(client, "test-agent", version="v1")

        assert latest_node._agent_version == "v2"
        assert latest_node._agent_reference_version is None
        assert explicit_node._agent_reference_version == "v1"

    def _make_node(
        self,
        agent_name: str = "test-agent",
        agent_version: str = "v1",
    ) -> Any:
        """Create a ResponsesAgentNode bypassing real client calls."""
        from langchain_azure_ai.agents._v2.base import (
            ResponsesAgentNode,
        )

        # We'll build the object manually, avoiding __init__ which calls
        # the real client.agents.get().
        node = object.__new__(ResponsesAgentNode)
        # RunnableCallable fields
        node.name = "ResponsesAgentV2"
        node.tags = None
        node.func = node._func
        node.afunc = node._afunc
        node.trace = True
        node.recurse = True

        mock_client = MagicMock()
        node._client = mock_client

        mock_agent = MagicMock()
        mock_agent.name = agent_name
        mock_agent.version = agent_version
        mock_agent.definition = {"model": "gpt-4.1"}
        node._agent = mock_agent
        node._agent_name = agent_name
        node._agent_version = agent_version
        node._agent_reference_version = agent_version
        node._uses_container_template = False
        node._extra_headers = {}

        return node

    @staticmethod
    def _make_response(mock_response: Any) -> Any:
        """Return the mock response for ``responses.create()``.

        ``_func()`` now uses ``proxy.invoke()`` which goes through
        ``_generate()`` (non-streaming) in unit tests (no
        ``StreamMessagesHandler`` callback present).  ``_generate()``
        calls ``responses.create()`` without ``stream=True`` and
        expects a plain response object.
        """
        return mock_response

    def test_agent_id_property(self) -> None:
        """Test that agent_id returns name:version."""
        node = self._make_node()
        assert node.agent_id == "test-agent:v1"

    def test_agent_id_property_none(self) -> None:
        """Test that agent_id returns None when name or version is None."""
        node = self._make_node()
        node._agent_name = None
        assert node.agent_id is None

    def test_delete_agent_from_node(self) -> None:
        """Test successful agent deletion."""
        node = self._make_node()
        node.delete_agent_from_node()

        node._client.agents.delete_version.assert_called_once_with(
            agent_name="test-agent",
            agent_version="v1",
        )
        assert node._agent is None
        assert node._agent_name is None
        assert node._agent_version is None
        assert node._agent_reference_version is None

    def test_delete_agent_from_node_no_agent_raises(self) -> None:
        """Test that deleting without an agent raises ValueError."""
        node = self._make_node()
        node._agent_name = None
        node._agent_version = None

        with pytest.raises(ValueError, match="does not have an associated agent"):
            node.delete_agent_from_node()

    def test_func_raises_when_agent_deleted(self) -> None:
        """Test that _func raises RuntimeError when agent is deleted."""
        node = self._make_node()
        node._agent = None

        state = {"messages": [HumanMessage(content="hi")]}
        config: Dict[str, Any] = {}

        with pytest.raises(RuntimeError, match="not been initialized"):
            node._func(state, config, store=None)

    def test_func_raises_on_unsupported_message(self) -> None:
        """Test that _func raises RuntimeError for unsupported message types."""
        node = self._make_node()

        # Use a BaseMessage that is not HumanMessage or ToolMessage
        from langchain_core.messages import SystemMessage

        state = {"messages": [SystemMessage(content="system prompt")]}
        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        # Mock the openai_client
        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        with pytest.raises(RuntimeError, match="Unsupported message type"):
            node._func(state, config, store=None)

    def test_func_human_message_new_conversation(self) -> None:
        """Test _func with a HumanMessage creates a new conversation."""
        node = self._make_node()
        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        # Mock conversation creation (V2: empty conversation)
        mock_conversation = MagicMock()
        mock_conversation.id = "conv_123"
        mock_openai.conversations.create.return_value = mock_conversation

        # Mock response
        mock_response = MagicMock()
        mock_response.id = "resp_456"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "Hello back!"
        mock_response.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_response)

        state = {"messages": [HumanMessage(content="Hello!")]}
        result = node._func(state, config, store=None)

        assert "messages" in result
        # The returned message must be AIMessage (type="ai"), not
        # AIMessageChunk (type="AIMessageChunk"), so that the graph
        # state holds proper complete messages.
        msg = result["messages"]
        assert isinstance(msg, AIMessage)
        assert type(msg) is AIMessage
        assert msg.type == "ai"
        assert result["azure_ai_agents_conversation_id"] == "conv_123"
        assert result["azure_ai_agents_previous_response_id"] == "resp_456"
        # V2 pattern: conversation created empty, input passed
        # directly to responses.create()
        mock_openai.conversations.create.assert_called_once_with()
        call_kwargs = mock_openai.responses.create.call_args.kwargs
        assert call_kwargs["input"] == "Hello!"
        assert call_kwargs["conversation"] == "conv_123"
        assert call_kwargs["extra_body"]["agent_reference"] == {
            "name": "test-agent",
            "type": "agent_reference",
            "version": "v1",
        }
        mock_openai.close.assert_called_once()

    def test_func_human_message_existing_conversation(self) -> None:
        """Test _func with HumanMessage reuses existing conversation and
        does not send previous_response_id."""
        node = self._make_node()
        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        mock_response = MagicMock()
        mock_response.id = "resp_789"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "I see"
        mock_response.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_response)

        state = {
            "messages": [HumanMessage(content="Follow up")],
            "azure_ai_agents_conversation_id": "conv_existing",
            "azure_ai_agents_previous_response_id": "resp_previous_turn",
            "azure_ai_agents_pending_type": None,
        }
        result = node._func(state, config, store=None)

        assert "messages" in result
        # V2 pattern: input goes directly to responses.create(),
        # not as conversation items
        call_kwargs = mock_openai.responses.create.call_args.kwargs
        assert call_kwargs["input"] == "Follow up"
        assert call_kwargs["conversation"] == "conv_existing"
        # previous_response_id must NOT be sent alongside conversation
        assert "previous_response_id" not in call_kwargs
        # Should not create new conversation or add items directly
        mock_openai.conversations.create.assert_not_called()
        mock_openai.conversations.items.create.assert_not_called()

    def test_func_tool_message_function_call(self) -> None:
        """Test _func with a ToolMessage for pending function calls."""
        node = self._make_node()

        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        mock_response = MagicMock()
        mock_response.id = "resp_tool"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "The sum is 3"
        mock_response.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_response)

        tool_msg = ToolMessage(content="3", tool_call_id="call_abc")
        state = {
            "messages": [tool_msg],
            "azure_ai_agents_conversation_id": "conv_123",
            "azure_ai_agents_previous_response_id": "resp_prev",
            "azure_ai_agents_pending_type": "function_call",
        }
        result = node._func(state, config, store=None)

        assert "messages" in result
        # Verify responses.create() was called with function call items
        call_kwargs = mock_openai.responses.create.call_args.kwargs
        input_items = call_kwargs["input"]
        types = [item["type"] for item in input_items]
        assert "function_call_output" in types
        assert call_kwargs["extra_body"]["agent_reference"] == {
            "name": "test-agent",
            "type": "agent_reference",
            "version": "v1",
        }
        # Tool output should use conversation (not previous_response_id)
        # so the resolution is persisted in the conversation history.
        assert call_kwargs["conversation"] == "conv_123"
        assert "previous_response_id" not in call_kwargs

    def test_func_tool_message_mcp_approval(self) -> None:
        """Test _func with a ToolMessage for MCP approval response."""
        node = self._make_node()

        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        mock_response = MagicMock()
        mock_response.id = "resp_approval"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "MCP tool ran successfully"
        mock_response.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_response)

        tool_msg = ToolMessage(
            content='{"approve": true}', tool_call_id="approval_req_1"
        )
        state = {
            "messages": [tool_msg],
            "azure_ai_agents_conversation_id": "conv_mcp",
            "azure_ai_agents_previous_response_id": "resp_mcp_prev",
            "azure_ai_agents_pending_type": "mcp_approval",
        }
        result = node._func(state, config, store=None)

        assert "messages" in result
        call_kwargs = mock_openai.responses.create.call_args.kwargs
        input_items = call_kwargs["input"]
        assert input_items[0]["type"] == "mcp_approval_response"
        assert input_items[0]["approve"] is True
        assert input_items[0]["approval_request_id"] == "approval_req_1"
        # MCP approval should use conversation (not previous_response_id)
        # so the resolution is persisted in the conversation history.
        assert call_kwargs["conversation"] == "conv_mcp"
        assert "previous_response_id" not in call_kwargs

    def test_func_submits_all_function_call_outputs(self) -> None:
        """Test _func submits every ToolMessage answering the last AIMessage."""
        node = self._make_node()

        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        mock_response = MagicMock()
        mock_response.id = "resp_tool"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "Sunny, 10:00"
        mock_response.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_response)

        state = {
            "messages": [
                HumanMessage(content="weather?"),
                AIMessage(
                    content="",
                    tool_calls=[{"id": "call_old", "name": "get_weather", "args": {}}],
                ),
                ToolMessage(content="rainy", tool_call_id="call_old"),
                AIMessage(content="It's rainy."),
                HumanMessage(content="weather and time?"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "call_a", "name": "get_weather", "args": {}},
                        {"id": "call_b", "name": "get_time", "args": {}},
                    ],
                ),
                ToolMessage(content="sunny", tool_call_id="call_a"),
                ToolMessage(content="10:00", tool_call_id="call_b"),
            ],
            "azure_ai_agents_conversation_id": "conv_123",
            "azure_ai_agents_previous_response_id": "resp_prev",
            "azure_ai_agents_pending_type": "function_call",
        }
        node._func(state, config, store=None)

        mock_openai.responses.create.assert_called_once()
        input_items = mock_openai.responses.create.call_args.kwargs["input"]
        assert input_items == [
            {"call_id": "call_a", "output": "sunny", "type": "function_call_output"},
            {"call_id": "call_b", "output": "10:00", "type": "function_call_output"},
        ]

    def test_func_submits_all_mcp_approval_responses(self) -> None:
        """Test _func submits a response for every pending MCP approval."""
        node = self._make_node()

        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        mock_response = MagicMock()
        mock_response.id = "resp_approval"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "Denied"
        mock_response.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_response)

        state = {
            "messages": [
                ToolMessage(content='{"approve": false}', tool_call_id="approval_1"),
                ToolMessage(content='{"approve": false}', tool_call_id="approval_2"),
            ],
            "azure_ai_agents_conversation_id": "conv_mcp",
            "azure_ai_agents_previous_response_id": "resp_mcp_prev",
            "azure_ai_agents_pending_type": "mcp_approval",
        }
        node._func(state, config, store=None)

        mock_openai.responses.create.assert_called_once()
        input_items = mock_openai.responses.create.call_args.kwargs["input"]
        assert [item["approval_request_id"] for item in input_items] == [
            "approval_1",
            "approval_2",
        ]
        assert all(item["type"] == "mcp_approval_response" for item in input_items)
        assert all(item["approve"] is False for item in input_items)

    def test_func_tool_message_no_pending_raises(self) -> None:
        """Test that ToolMessage without pending calls raises RuntimeError."""
        node = self._make_node()

        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}
        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        tool_msg = ToolMessage(content="result", tool_call_id="call_orphan")
        state = {"messages": [tool_msg]}

        with pytest.raises(RuntimeError, match="No pending function calls"):
            node._func(state, config, store=None)

    @pytest.mark.parametrize("schema", ["AgentState", "MessagesState"])
    def test_graph_without_agent_state_fields_raises_clear_error(
        self, schema: str
    ) -> None:
        """The error for a tool output names the state fields the node needs."""
        from langchain.agents import AgentState
        from langchain_core.tools import tool as lc_tool
        from langgraph.graph import START, MessagesState, StateGraph
        from langgraph.prebuilt.tool_node import ToolNode

        from langchain_azure_ai.agents._v2.base import ResponsesAgentNode
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            external_tools_condition,
        )

        @lc_tool
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        function_call = MagicMock()
        function_call.type = "function_call"
        function_call.call_id = "call_abc"
        function_call.name = "add"
        function_call.arguments = '{"a": 5, "b": 8}'

        mock_response = MagicMock()
        mock_response.id = "resp_1"
        mock_response.status = "completed"
        mock_response.output = [function_call]
        mock_response.output_text = None
        mock_response.usage = None

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.conversations.create.return_value = MagicMock(id="conv_123")
        mock_openai.responses.create.return_value = mock_response

        mock_agent = MagicMock()
        mock_agent.name = "test-agent"
        mock_agent.version = "v1"
        mock_agent.definition = {"model": "gpt-4.1"}
        mock_client = MagicMock()
        mock_client.agents.get_version.return_value = mock_agent
        mock_client.get_openai_client.return_value = mock_openai

        builder = StateGraph(AgentState if schema == "AgentState" else MessagesState)
        builder.add_node("agent", ResponsesAgentNode(mock_client, "test-agent", "v1"))
        builder.add_node("tools", ToolNode([add]))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", external_tools_condition)
        builder.add_edge("tools", "agent")
        graph = builder.compile()

        with pytest.raises(RuntimeError, match="AgentServiceAgentState"):
            graph.invoke({"messages": [HumanMessage(content="5 + 8?")]})
        mock_openai.responses.create.assert_called_once()

    @pytest.mark.parametrize("stream", [False, True])
    def test_completed_response_without_text(self, stream: bool) -> None:
        """A completed response without text returns an empty message."""
        from langgraph.graph import START, StateGraph

        from langchain_azure_ai.agents._v2.base import (
            AgentServiceAgentState,
            ResponsesAgentNode,
        )

        mock_response = MagicMock()
        mock_response.id = "resp_1"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = None
        mock_response.usage = None

        completed_event = MagicMock()
        completed_event.type = "response.completed"
        completed_event.response = mock_response
        stream_ctx = MagicMock()
        stream_ctx.__enter__.return_value = iter([completed_event])

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.conversations.create.return_value = MagicMock(id="conv_123")
        mock_openai.responses.create.return_value = (
            stream_ctx if stream else mock_response
        )

        mock_agent = MagicMock()
        mock_agent.name = "test-agent"
        mock_agent.version = "v1"
        mock_agent.definition = {"model": "gpt-4.1"}
        mock_client = MagicMock()
        mock_client.agents.get_version.return_value = mock_agent
        mock_client.get_openai_client.return_value = mock_openai

        builder = StateGraph(AgentServiceAgentState)
        builder.add_node("agent", ResponsesAgentNode(mock_client, "test-agent", "v1"))
        builder.add_edge(START, "agent")
        graph = builder.compile()

        inputs: Any = {"messages": [HumanMessage(content="hi")]}
        result: Any = None
        if stream:
            # "messages" makes the node stream the response.
            for mode, chunk in graph.stream(inputs, stream_mode=["messages", "values"]):
                if mode == "values":
                    result = chunk
        else:
            result = graph.invoke(inputs)

        last = result["messages"][-1]
        assert isinstance(last, AIMessage)
        assert last.content == ""
        assert result["azure_ai_agents_conversation_id"] == "conv_123"

    def test_func_tracks_pending_after_function_call_response(self) -> None:
        """Test that pending function calls are tracked from response."""
        node = self._make_node()
        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        mock_conversation = MagicMock()
        mock_conversation.id = "conv_fc"
        mock_openai.conversations.create.return_value = mock_conversation

        # Response with a function call
        mock_fc = MagicMock()
        mock_fc.type = "function_call"
        mock_fc.call_id = "call_new"
        mock_fc.name = "multiply"
        mock_fc.arguments = '{"a": 3, "b": 4}'

        mock_response = MagicMock()
        mock_response.id = "resp_fc"
        mock_response.status = "completed"
        mock_response.output = [mock_fc]
        mock_response.output_text = None
        mock_response.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_response)

        state = {"messages": [HumanMessage(content="multiply 3 by 4")]}
        result = node._func(state, config, store=None)

        # The returned state should indicate pending function calls
        assert result["azure_ai_agents_pending_type"] == "function_call"
        # The returned message must be a proper AIMessage with tool_calls,
        # not an AIMessageChunk.
        msg = result["messages"]
        assert isinstance(msg, AIMessage)
        assert type(msg) is AIMessage
        assert msg.type == "ai"
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0]["name"] == "multiply"

    def test_func_human_message_with_file_uploads(self) -> None:
        """Test _func with a HumanMessage containing file blocks for code interpreter.

        When the agent uses the ``{{container_id}}`` template (indicated by
        ``_uses_container_template = True``), file blocks should be uploaded
        to a new container and the container ID passed via
        ``structured_inputs`` in extra_body.
        """
        import base64

        node = self._make_node()
        # Enable the container-template pattern.
        node._uses_container_template = True
        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        # Mock container creation
        mock_container = MagicMock()
        mock_container.id = "container_abc123"
        mock_openai.containers.create.return_value = mock_container

        # Mock conversation creation
        mock_conversation = MagicMock()
        mock_conversation.id = "conv_files"
        mock_openai.conversations.create.return_value = mock_conversation

        # Mock response
        mock_response = MagicMock()
        mock_response.id = "resp_files"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "Here is your chart."
        mock_response.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_response)

        raw_data = b"month,sales\nJan,100"
        b64_data = base64.b64encode(raw_data).decode("utf-8")
        state = {
            "messages": [
                HumanMessage(
                    content=[
                        {
                            "type": "file",
                            "source_type": "base64",
                            "mime_type": "text/csv",
                            "base64": b64_data,
                        },
                        {"type": "text", "text": "make a chart"},
                    ]
                )
            ]
        }
        result = node._func(state, config, store=None)

        assert "messages" in result
        # Conversation created empty
        mock_openai.conversations.create.assert_called_once_with()
        # No conversation items created
        mock_openai.conversations.items.create.assert_not_called()
        # Container created for file uploads
        mock_openai.containers.create.assert_called_once()
        # File uploaded to the container
        mock_openai.containers.files.create.assert_called_once()
        container_call = mock_openai.containers.files.create.call_args.kwargs
        assert container_call["container_id"] == "container_abc123"
        # Text goes to responses.create() as input (list form after file
        # block removal, wrapped as a user-role message).
        resp_call = mock_openai.responses.create.call_args.kwargs
        resp_input = resp_call["input"]
        assert isinstance(resp_input, list)
        assert len(resp_input) == 1
        assert resp_input[0]["role"] == "user"
        # The remaining text content block
        assert any(
            getattr(part, "text", None) == "make a chart"
            for part in resp_input[0]["content"]
        )
        assert resp_call["conversation"] == "conv_files"
        # No tools parameter — file access is via structured_inputs
        assert "tools" not in resp_call
        # structured_inputs passed in extra_body with container_id
        extra_body = resp_call["extra_body"]
        assert extra_body["structured_inputs"] == {
            "container_id": "container_abc123",
        }

    def test_func_multi_turn_conversation(self) -> None:
        """Test that multiple HumanMessage invocations reuse the same
        conversation and never send previous_response_id."""
        node = self._make_node()
        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        # Mock conversation creation (only on first call)
        mock_conversation = MagicMock()
        mock_conversation.id = "conv_multi"
        mock_openai.conversations.create.return_value = mock_conversation

        # --- Turn 1 ---
        mock_resp_1 = MagicMock()
        mock_resp_1.id = "resp_turn1"
        mock_resp_1.status = "completed"
        mock_resp_1.output = []
        mock_resp_1.output_text = "Hi there!"
        mock_resp_1.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_resp_1)

        state1 = {"messages": [HumanMessage(content="Hello")]}
        result1 = node._func(state1, config, store=None)

        assert "messages" in result1
        assert result1["azure_ai_agents_conversation_id"] == "conv_multi"
        assert result1["azure_ai_agents_previous_response_id"] == "resp_turn1"
        mock_openai.conversations.create.assert_called_once()

        call1_kwargs = mock_openai.responses.create.call_args.kwargs
        assert call1_kwargs["conversation"] == "conv_multi"
        assert "previous_response_id" not in call1_kwargs

        # --- Turn 2 ---
        # Pass state from turn 1 forward (simulating the graph's state
        # merge between node invocations).
        mock_resp_2 = MagicMock()
        mock_resp_2.id = "resp_turn2"
        mock_resp_2.status = "completed"
        mock_resp_2.output = []
        mock_resp_2.output_text = "Sure thing."
        mock_resp_2.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_resp_2)

        state2 = {
            "messages": [HumanMessage(content="Follow up question")],
            "azure_ai_agents_conversation_id": result1[
                "azure_ai_agents_conversation_id"
            ],
            "azure_ai_agents_previous_response_id": result1[
                "azure_ai_agents_previous_response_id"
            ],
            "azure_ai_agents_pending_type": result1["azure_ai_agents_pending_type"],
        }
        result2 = node._func(state2, config, store=None)

        assert "messages" in result2
        # Conversation ID stays the same
        assert result2["azure_ai_agents_conversation_id"] == "conv_multi"
        assert result2["azure_ai_agents_previous_response_id"] == "resp_turn2"
        # No second conversation created
        mock_openai.conversations.create.assert_called_once()

        call2_kwargs = mock_openai.responses.create.call_args.kwargs
        assert call2_kwargs["conversation"] == "conv_multi"
        assert call2_kwargs["input"] == "Follow up question"
        # previous_response_id must NOT be sent
        assert "previous_response_id" not in call2_kwargs

        # --- Turn 3 ---
        mock_resp_3 = MagicMock()
        mock_resp_3.id = "resp_turn3"
        mock_resp_3.status = "completed"
        mock_resp_3.output = []
        mock_resp_3.output_text = "Goodbye."
        mock_resp_3.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_resp_3)

        state3 = {
            "messages": [HumanMessage(content="Third message")],
            "azure_ai_agents_conversation_id": result2[
                "azure_ai_agents_conversation_id"
            ],
            "azure_ai_agents_previous_response_id": result2[
                "azure_ai_agents_previous_response_id"
            ],
            "azure_ai_agents_pending_type": result2["azure_ai_agents_pending_type"],
        }
        result3 = node._func(state3, config, store=None)

        assert "messages" in result3
        assert result3["azure_ai_agents_conversation_id"] == "conv_multi"
        assert result3["azure_ai_agents_previous_response_id"] == "resp_turn3"
        mock_openai.conversations.create.assert_called_once()

        call3_kwargs = mock_openai.responses.create.call_args.kwargs
        assert call3_kwargs["conversation"] == "conv_multi"
        assert "previous_response_id" not in call3_kwargs

    def test_func_tool_call_then_new_turn(self) -> None:
        """Test that a tool-call loop within a turn uses
        previous_response_id, and the following HumanMessage turn
        clears it and uses conversation instead."""
        node = self._make_node()
        config: Dict[str, Any] = {"callbacks": None, "metadata": None, "tags": None}

        mock_openai = MagicMock(spec=OpenAI)
        node._client.get_openai_client.return_value = mock_openai

        # --- Turn 1: HumanMessage that triggers a function call ---
        mock_conversation = MagicMock()
        mock_conversation.id = "conv_tool_turn"
        mock_openai.conversations.create.return_value = mock_conversation

        mock_fc = MagicMock()
        mock_fc.type = "function_call"
        mock_fc.call_id = "call_1"
        mock_fc.name = "add"
        mock_fc.arguments = '{"a": 1, "b": 2}'

        mock_resp_fc = MagicMock()
        mock_resp_fc.id = "resp_fc"
        mock_resp_fc.status = "completed"
        mock_resp_fc.output = [mock_fc]
        mock_resp_fc.output_text = None
        mock_resp_fc.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_resp_fc)

        state_human = {"messages": [HumanMessage(content="add 1 and 2")]}
        result_fc = node._func(state_human, config, store=None)

        assert result_fc["azure_ai_agents_previous_response_id"] == "resp_fc"
        assert result_fc["azure_ai_agents_conversation_id"] == "conv_tool_turn"
        assert result_fc["azure_ai_agents_pending_type"] == "function_call"

        # --- Tool output: ToolMessage uses previous_response_id ---
        mock_resp_tool = MagicMock()
        mock_resp_tool.id = "resp_tool_done"
        mock_resp_tool.status = "completed"
        mock_resp_tool.output = []
        mock_resp_tool.output_text = "The answer is 3"
        mock_resp_tool.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_resp_tool)

        tool_msg = ToolMessage(content="3", tool_call_id="call_1")
        state_tool = {
            "messages": [tool_msg],
            "azure_ai_agents_conversation_id": result_fc[
                "azure_ai_agents_conversation_id"
            ],
            "azure_ai_agents_previous_response_id": result_fc[
                "azure_ai_agents_previous_response_id"
            ],
            "azure_ai_agents_pending_type": result_fc["azure_ai_agents_pending_type"],
        }
        result_tool = node._func(state_tool, config, store=None)

        # ToolMessage path should use conversation so the tool-call
        # resolution is persisted in the conversation history.
        tool_call_kwargs = mock_openai.responses.create.call_args.kwargs
        assert tool_call_kwargs["conversation"] == "conv_tool_turn"
        assert "previous_response_id" not in tool_call_kwargs
        assert result_tool["azure_ai_agents_previous_response_id"] == "resp_tool_done"

        # --- Turn 2: New HumanMessage should use conversation, not
        #     previous_response_id ---
        mock_resp_turn2 = MagicMock()
        mock_resp_turn2.id = "resp_turn2"
        mock_resp_turn2.status = "completed"
        mock_resp_turn2.output = []
        mock_resp_turn2.output_text = "Hello again"
        mock_resp_turn2.usage = None
        mock_openai.responses.create.return_value = self._make_response(mock_resp_turn2)

        state_human2 = {
            "messages": [HumanMessage(content="now multiply 3 by 4")],
            "azure_ai_agents_conversation_id": result_tool[
                "azure_ai_agents_conversation_id"
            ],
            "azure_ai_agents_previous_response_id": result_tool[
                "azure_ai_agents_previous_response_id"
            ],
            "azure_ai_agents_pending_type": result_tool["azure_ai_agents_pending_type"],
        }
        _ = node._func(state_human2, config, store=None)

        turn2_kwargs = mock_openai.responses.create.call_args.kwargs
        assert turn2_kwargs["conversation"] == "conv_tool_turn"
        assert turn2_kwargs["input"] == "now multiply 3 by 4"
        # previous_response_id must NOT be sent
        assert "previous_response_id" not in turn2_kwargs
        # Conversation was only created once
        mock_openai.conversations.create.assert_called_once()


# ---------------------------------------------------------------------------
# Additional coverage for AgentServiceFactory
# ---------------------------------------------------------------------------


class TestAgentServiceFactoryAdditional:
    """Additional tests for AgentServiceFactory."""

    def test_delete_agent_with_node(self) -> None:
        """Test deleting an agent via ResponsesAgentNode."""
        from langchain_azure_ai.agents._v2.base import (
            ResponsesAgentNode,
        )
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")

        mock_node = MagicMock(spec=ResponsesAgentNode)
        factory.delete_agent(mock_node)
        mock_node.delete_agent_from_node.assert_called_once()

    def test_delete_agent_with_graph(self) -> None:
        """Test deleting an agent from a compiled state graph."""
        from langgraph.graph.state import CompiledStateGraph

        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")

        mock_graph = MagicMock(spec=CompiledStateGraph)
        mock_node = MagicMock()
        mock_node.metadata = {"agent_id": "my-agent:v2"}
        mock_graph.nodes = {"foundryAgent": mock_node}

        mock_client = MagicMock()
        with patch.object(factory, "_initialize_client", return_value=mock_client):
            factory.delete_agent(mock_graph)

        mock_client.agents.delete_version.assert_called_once_with(
            agent_name="my-agent",
            agent_version="v2",
        )

    def test_delete_agent_invalid_type_raises(self) -> None:
        """Test that invalid agent type raises ValueError."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")

        with pytest.raises(ValueError, match="CompiledStateGraph"):
            factory.delete_agent("not_an_agent")  # type: ignore[arg-type]

    def test_delete_agent_no_ids_in_graph(self) -> None:
        """Test deleting when no agent IDs found in graph metadata."""
        from langgraph.graph.state import CompiledStateGraph

        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            AgentServiceFactory,
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")

        mock_graph = MagicMock(spec=CompiledStateGraph)
        mock_node = MagicMock()
        mock_node.metadata = {}  # No agent_id
        mock_graph.nodes = {"foundryAgent": mock_node}

        mock_client = MagicMock()
        with patch.object(factory, "_initialize_client", return_value=mock_client):
            # Should not raise, just log a warning
            factory.delete_agent(mock_graph)

        mock_client.agents.delete_version.assert_not_called()

    def test_external_tools_condition_with_tool_calls(self) -> None:
        """Test external_tools_condition routes to tools."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            external_tools_condition,
        )

        ai_msg = AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "f1", "args": {}}],
        )
        result = external_tools_condition({"messages": [ai_msg]})  # type: ignore[arg-type]
        assert result == "tools"

    def test_external_tools_condition_without_tool_calls(self) -> None:
        """Test external_tools_condition routes to end."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            external_tools_condition,
        )

        ai_msg = AIMessage(content="Done")
        result = external_tools_condition({"messages": [ai_msg]})  # type: ignore[arg-type]
        assert result == "__end__"


# ---------------------------------------------------------------------------
# Tests for AgentServiceBaseToolV2 extra_headers
# ---------------------------------------------------------------------------


class TestAgentServiceBaseToolV2ExtraHeaders:
    """Tests for AgentServiceBaseToolV2 extra_headers support."""

    def test_extra_headers_default_none(self) -> None:
        """Test that extra_headers defaults to None."""
        from azure.ai.projects.models import (
            AutoCodeInterpreterToolParam,
            CodeInterpreterTool,
        )

        wrapper = AgentServiceBaseToolV2(
            tool=CodeInterpreterTool(container=AutoCodeInterpreterToolParam())
        )
        assert wrapper.extra_headers is None

    def test_extra_headers_set(self) -> None:
        """Test that extra_headers can be set."""
        from azure.ai.projects.models import (
            AutoCodeInterpreterToolParam,
            CodeInterpreterTool,
        )

        headers = {"x-ms-oai-image-generation-deployment": "gpt-image-1"}
        wrapper = AgentServiceBaseToolV2(
            tool=CodeInterpreterTool(container=AutoCodeInterpreterToolParam()),
            extra_headers=headers,
        )
        assert wrapper.extra_headers == headers

    def test_extra_headers_collected_on_node(self) -> None:
        """Test that extra headers from tools are collected."""
        from azure.ai.projects.models import (
            AutoCodeInterpreterToolParam,
            CodeInterpreterTool,
        )

        from langchain_azure_ai.agents._v2.prebuilt.factory import AgentServiceFactory

        mock_agent_version = MagicMock()
        mock_agent_version.name = "test-agent"
        mock_agent_version.version = "1"
        mock_agent_version.id = "abc"

        mock_client = MagicMock()
        mock_client.agents.create_version.return_value = mock_agent_version

        tool_with_headers = AgentServiceBaseToolV2(
            tool=CodeInterpreterTool(container=AutoCodeInterpreterToolParam()),
            extra_headers={"x-custom-header": "value1"},
        )
        tool_without_headers = AgentServiceBaseToolV2(
            tool=CodeInterpreterTool(container=AutoCodeInterpreterToolParam()),
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")
        with patch.object(factory, "_initialize_client", return_value=mock_client):
            node = factory.create_prompt_agent_node(
                name="test",
                model="gpt-4",
                instructions="test",
                tools=[tool_with_headers, tool_without_headers],
            )
        assert node._extra_headers == {"x-custom-header": "value1"}

    def test_multiple_extra_headers_merged(self) -> None:
        """Test that extra headers from multiple tools are merged."""
        from azure.ai.projects.models import (
            AutoCodeInterpreterToolParam,
            CodeInterpreterTool,
        )

        from langchain_azure_ai.agents._v2.prebuilt.factory import AgentServiceFactory

        mock_agent_version = MagicMock()
        mock_agent_version.name = "test-agent"
        mock_agent_version.version = "1"
        mock_agent_version.id = "abc"

        mock_client = MagicMock()
        mock_client.agents.create_version.return_value = mock_agent_version

        tool1 = AgentServiceBaseToolV2(
            tool=CodeInterpreterTool(container=AutoCodeInterpreterToolParam()),
            extra_headers={"x-header-a": "val-a"},
        )
        tool2 = AgentServiceBaseToolV2(
            tool=CodeInterpreterTool(container=AutoCodeInterpreterToolParam()),
            extra_headers={"x-header-b": "val-b"},
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")
        with patch.object(factory, "_initialize_client", return_value=mock_client):
            node = factory.create_prompt_agent_node(
                name="test",
                model="gpt-4",
                instructions="test",
                tools=[tool1, tool2],
            )
        assert node._extra_headers == {
            "x-header-a": "val-a",
            "x-header-b": "val-b",
        }

    def test_no_tools_no_extra_headers(self) -> None:
        """Test that no tools means empty extra_headers."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import AgentServiceFactory

        mock_agent_version = MagicMock()
        mock_agent_version.name = "test-agent"
        mock_agent_version.version = "1"
        mock_agent_version.id = "abc"

        mock_client = MagicMock()
        mock_client.agents.create_version.return_value = mock_agent_version

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")
        with patch.object(factory, "_initialize_client", return_value=mock_client):
            node = factory.create_prompt_agent_node(
                name="test",
                model="gpt-4",
                instructions="test",
            )
        assert node._extra_headers == {}

    def test_extra_headers_passed_to_responses_create_human_message(
        self,
    ) -> None:
        """Test extra_headers are passed to responses.create() for HumanMessage."""
        from azure.ai.projects.models import (
            AutoCodeInterpreterToolParam,
            CodeInterpreterTool,
        )

        from langchain_azure_ai.agents._v2.prebuilt.factory import AgentServiceFactory

        mock_agent_version = MagicMock()
        mock_agent_version.name = "test-agent"
        mock_agent_version.version = "1"
        mock_agent_version.id = "abc"
        mock_agent_version.definition = {"model": "gpt-4"}

        mock_openai = MagicMock(spec=OpenAI)

        mock_client = MagicMock()
        mock_client.agents.create_version.return_value = mock_agent_version
        mock_client.agents.get_version.return_value = mock_agent_version
        mock_client.get_openai_client.return_value = mock_openai

        mock_conversation = MagicMock()
        mock_conversation.id = "conv-123"
        mock_openai.conversations.create.return_value = mock_conversation

        # Build a mock response for _func's proxy.invoke() path.
        mock_response = MagicMock()
        mock_response.id = "resp-123"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "hello"
        mock_response.usage = None
        mock_openai.responses.create.return_value = mock_response

        tool = AgentServiceBaseToolV2(
            tool=CodeInterpreterTool(container=AutoCodeInterpreterToolParam()),
            extra_headers={
                "x-ms-oai-image-generation-deployment": "gpt-image-1",
            },
        )

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")
        with patch.object(factory, "_initialize_client", return_value=mock_client):
            node = factory.create_prompt_agent_node(
                name="test",
                model="gpt-4",
                instructions="test",
                tools=[tool],
            )

        # Verify get_version was called with the correct parameters.
        mock_client.agents.get_version.assert_called_once_with(
            agent_name="test",
            agent_version=mock_agent_version.version,
        )

        state = {"messages": [HumanMessage(content="draw a cat")]}
        config: Dict[str, Any] = {
            "callbacks": None,
            "metadata": None,
            "tags": None,
        }

        node._func(state, config, store=None)  # type: ignore[arg-type, type-var]

        # Verify extra_headers was passed to the streaming endpoint.
        call_kwargs = mock_openai.responses.create.call_args
        assert "extra_headers" in call_kwargs.kwargs or (
            call_kwargs[1] and "extra_headers" in call_kwargs[1]
        )
        passed_headers = call_kwargs.kwargs.get(
            "extra_headers", call_kwargs[1].get("extra_headers")
        )
        assert passed_headers == {
            "x-ms-oai-image-generation-deployment": "gpt-image-1",
        }


# ---------------------------------------------------------------------------
# Tests for middleware support in AgentServiceFactory
# ---------------------------------------------------------------------------


class TestMiddlewareSupport:
    """Tests for middleware support in AgentServiceFactory.create_prompt_agent."""

    def _make_factory_and_client(self) -> tuple:
        """Helper: return a factory and its mocked AIProjectClient."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import AgentServiceFactory

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")

        mock_agent_version = MagicMock()
        mock_agent_version.name = "test-agent"
        mock_agent_version.version = "1"
        mock_agent_version.id = "test-agent:1"
        mock_agent_version.definition = {"model": "gpt-4.1"}

        mock_client = MagicMock()
        mock_client.agents.create_version.return_value = mock_agent_version

        return factory, mock_client

    def test_no_middleware_creates_simple_graph(self) -> None:
        """Test that no middleware produces a simple two-node graph."""
        factory, mock_client = self._make_factory_and_client()

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
            )

        node_names = set(graph.nodes.keys())
        assert "foundryAgent" in node_names
        # No middleware nodes should be present
        assert not any(".before_agent" in n or ".after_agent" in n for n in node_names)

    def test_before_agent_middleware_adds_node(self) -> None:
        """Test that before_agent middleware creates the right node."""
        from langchain.agents.middleware.types import AgentMiddleware

        class MyMiddleware(AgentMiddleware):
            @property
            def name(self) -> str:
                return "MyMiddleware"

            def before_agent(self, state: dict, runtime: object) -> None:  # type: ignore[override]
                return None

        factory, mock_client = self._make_factory_and_client()

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                middleware=[MyMiddleware()],
            )

        node_names = set(graph.nodes.keys())
        assert "MyMiddleware.before_agent" in node_names
        assert "foundryAgent" in node_names

    def test_after_agent_middleware_adds_node(self) -> None:
        """Test that after_agent middleware creates the right node."""
        from langchain.agents.middleware.types import AgentMiddleware

        class MyMiddleware(AgentMiddleware):
            @property
            def name(self) -> str:
                return "MyMiddleware"

            def after_agent(self, state: dict, runtime: object) -> None:  # type: ignore[override]
                return None

        factory, mock_client = self._make_factory_and_client()

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                middleware=[MyMiddleware()],
            )

        node_names = set(graph.nodes.keys())
        assert "MyMiddleware.after_agent" in node_names
        assert "foundryAgent" in node_names

    def test_multiple_middleware_adds_multiple_nodes(self) -> None:
        """Test that multiple middleware each get their own nodes."""
        from langchain.agents.middleware.types import AgentMiddleware

        class MiddlewareA(AgentMiddleware):
            @property
            def name(self) -> str:
                return "MiddlewareA"

            def before_agent(self, state: dict, runtime: object) -> None:  # type: ignore[override]
                return None

        class MiddlewareB(AgentMiddleware):
            @property
            def name(self) -> str:
                return "MiddlewareB"

            def after_agent(self, state: dict, runtime: object) -> None:  # type: ignore[override]
                return None

        factory, mock_client = self._make_factory_and_client()

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                middleware=[MiddlewareA(), MiddlewareB()],
            )

        node_names = set(graph.nodes.keys())
        assert "MiddlewareA.before_agent" in node_names
        assert "MiddlewareB.after_agent" in node_names

    def test_middleware_with_extra_state_fields(self) -> None:
        """Test that middleware state schemas are merged into the graph state."""
        from typing import Optional

        from langchain.agents.middleware.types import AgentMiddleware
        from typing_extensions import TypedDict

        from langchain_azure_ai.agents._v2.prebuilt.factory import _resolve_state_schema

        class CustomState(TypedDict):
            my_custom_field: Optional[str]

        class MyMiddleware(AgentMiddleware):
            state_schema = CustomState  # type: ignore[assignment]

            @property
            def name(self) -> str:
                return "MyMiddleware"

            def before_agent(self, state: dict, runtime: object) -> None:  # type: ignore[override]
                return None

        from langchain_azure_ai.agents._v2.base import (
            AgentServiceAgentState,
        )

        merged = _resolve_state_schema(
            {AgentServiceAgentState, CustomState}, "TestSchema"
        )
        hints = merged.__annotations__
        assert "my_custom_field" in hints
        assert "messages" in hints

    def test_private_middleware_state_is_not_in_graph_schemas(self) -> None:
        """Fields omitted from the input or output schema stay out of them."""
        from typing import Annotated

        from langchain.agents.middleware.types import (
            AgentMiddleware,
            AgentState,
            OmitFromInput,
            OmitFromOutput,
            PrivateStateAttr,
        )
        from typing_extensions import NotRequired

        class CustomState(AgentState):
            private_field: NotRequired[Annotated[int, PrivateStateAttr]]
            input_field: NotRequired[Annotated[int, OmitFromOutput]]
            output_field: NotRequired[Annotated[int, OmitFromInput]]
            public_field: NotRequired[int]

        class MyMiddleware(AgentMiddleware):
            state_schema = CustomState

            @property
            def name(self) -> str:
                return "MyMiddleware"

            def before_agent(self, state: dict, runtime: object) -> None:  # type: ignore[override]
                return None

        factory, mock_client = self._make_factory_and_client()

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                middleware=[MyMiddleware()],
            )

        input_fields = set(graph.get_input_jsonschema()["properties"])
        output_fields = set(graph.get_output_jsonschema()["properties"])
        assert {
            "messages",
            "azure_ai_agents_conversation_id",
            "input_field",
            "public_field",
        } <= input_fields
        assert (
            not {
                "jump_to",
                "structured_response",
                "private_field",
                "output_field",
            }
            & input_fields
        )
        assert {
            "messages",
            "azure_ai_agents_conversation_id",
            "structured_response",
            "output_field",
            "public_field",
        } <= output_fields
        assert not {"jump_to", "private_field", "input_field"} & output_fields

    def test_private_middleware_state_is_kept_in_graph_state(self) -> None:
        """Private fields reach later nodes and the checkpoint, not the result."""
        from typing import Annotated

        from langchain.agents.middleware.types import (
            AgentMiddleware,
            AgentState,
            PrivateStateAttr,
        )
        from langgraph.checkpoint.memory import InMemorySaver
        from typing_extensions import NotRequired

        class CustomState(AgentState):
            private_field: NotRequired[Annotated[int, PrivateStateAttr]]

        seen: list[Any] = []

        class MyMiddleware(AgentMiddleware):
            state_schema = CustomState

            @property
            def name(self) -> str:
                return "MyMiddleware"

            def before_agent(self, state: dict, runtime: object) -> dict:  # type: ignore[override]
                return {"private_field": 1}

            def after_agent(self, state: dict, runtime: object) -> None:  # type: ignore[override]
                seen.append(state.get("private_field"))

        mock_response = MagicMock()
        mock_response.id = "resp_001"
        mock_response.status = "completed"
        mock_response.output = []
        mock_response.output_text = "Hello from the agent"
        mock_response.usage = None
        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.responses.create.return_value = mock_response
        mock_openai.conversations.create.return_value = MagicMock(id="conv_001")

        factory, mock_client = self._make_factory_and_client()
        mock_client.agents.get_version.return_value = (
            mock_client.agents.create_version.return_value
        )
        mock_client.get_openai_client.return_value = mock_openai

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                middleware=[MyMiddleware()],
                checkpointer=InMemorySaver(),
            )
            config: Any = {"configurable": {"thread_id": "thread"}}
            result = graph.invoke({"messages": [HumanMessage(content="hi")]}, config)

        assert seen == [1]
        assert "private_field" not in result
        assert result["messages"][-1].content == "Hello from the agent"
        assert graph.get_state(config).values["private_field"] == 1

    def test_middleware_tools_added_to_tool_node(self) -> None:
        """Test that tools from middleware are included in the ToolNode."""
        from langchain.agents.middleware.types import AgentMiddleware
        from langchain_core.tools import tool as lc_tool

        @lc_tool
        def middleware_tool(x: int) -> int:
            """Multiply x by two."""
            return x * 2

        class MyMiddleware(AgentMiddleware):
            tools = [middleware_tool]  # type: ignore[assignment]

            @property
            def name(self) -> str:
                return "MyMiddleware"

        factory, mock_client = self._make_factory_and_client()

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                middleware=[MyMiddleware()],
            )

        node_names = set(graph.nodes.keys())
        assert "tools" in node_names

    def test_wrap_tool_call_middleware_creates_tool_node_with_wrapper(self) -> None:
        """Test that wrap_tool_call middleware passes wrapper to ToolNode."""
        from langchain.agents.middleware.types import AgentMiddleware, ToolCallRequest
        from langchain_core.messages import ToolMessage
        from langchain_core.tools import tool as lc_tool

        @lc_tool
        def my_tool(x: int) -> int:
            """Double x."""
            return x * 2

        calls_log = []

        class WrapMiddleware(AgentMiddleware):
            @property
            def name(self) -> str:
                return "WrapMiddleware"

            def wrap_tool_call(
                self,
                request: ToolCallRequest,
                handler: Callable[[ToolCallRequest], Union[ToolMessage, Command[Any]]],
            ) -> Union[ToolMessage, Command[Any]]:
                calls_log.append("before")
                result = handler(request)
                calls_log.append("after")
                return result

        factory, mock_client = self._make_factory_and_client()

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                tools=[my_tool],
                middleware=[WrapMiddleware()],
            )

        # Graph should have a tools node since we have client-side tools
        node_names = set(graph.nodes.keys())
        assert "tools" in node_names

    def test_routing_condition_with_exit_node(self) -> None:
        """Test _make_agent_routing_condition returns custom exit_node."""
        from langchain_core.messages import AIMessage

        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            _make_agent_routing_condition,
        )

        condition = _make_agent_routing_condition(
            has_tools_node=False,
            has_mcp_approval_node=False,
            end_destination="MyMiddleware.after_agent",
        )

        state = {"messages": [AIMessage(content="done")]}
        assert condition(state) == "MyMiddleware.after_agent"  # type: ignore[arg-type]

    def test_routing_condition_default_end(self) -> None:
        """Test _make_agent_routing_condition defaults to __end__."""
        from langchain_core.messages import AIMessage

        from langchain_azure_ai.agents._v2.prebuilt.factory import (
            _make_agent_routing_condition,
        )

        condition = _make_agent_routing_condition(
            has_tools_node=False,
            has_mcp_approval_node=False,
        )

        state = {"messages": [AIMessage(content="done")]}
        assert condition(state) == "__end__"  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Tests for create_prompt_agent with a custom state_schema
# ---------------------------------------------------------------------------


def _state_schema(kind: str) -> Any:
    """Return a state schema without the ``AgentServiceAgentState`` fields."""
    from langchain.agents import AgentState
    from langgraph.graph import MessagesState
    from typing_extensions import NotRequired

    class CustomState(AgentState):
        user_name: NotRequired[str]

    return {
        "agent_state": AgentState,
        "messages_state": MessagesState,
        "custom_state": CustomState,
    }[kind]


class TestCustomStateSchema:
    """Tests for ``create_prompt_agent`` with a custom ``state_schema``."""

    @staticmethod
    def _make_factory_and_openai() -> tuple:
        """Return a factory, its mocked project client and OpenAI client."""
        from langchain_azure_ai.agents._v2.prebuilt.factory import AgentServiceFactory

        factory = AgentServiceFactory(project_endpoint="https://test.endpoint.com")

        mock_agent_version = MagicMock()
        mock_agent_version.name = "test-agent"
        mock_agent_version.version = "1"
        mock_agent_version.definition = {"model": "gpt-4.1"}

        mock_openai = MagicMock(spec=OpenAI)
        mock_openai.conversations.create.return_value = MagicMock(id="conv_123")

        mock_client = MagicMock()
        mock_client.agents.create_version.return_value = mock_agent_version
        mock_client.agents.get_version.return_value = mock_agent_version
        mock_client.get_openai_client.return_value = mock_openai

        return factory, mock_client, mock_openai

    @staticmethod
    def _response(response_id: str, output: list, output_text: Any = None) -> Any:
        """Return a mocked completed ``Response``."""
        mock_response = MagicMock()
        mock_response.id = response_id
        mock_response.status = "completed"
        mock_response.output = output
        mock_response.output_text = output_text
        mock_response.usage = None
        return mock_response

    @pytest.mark.parametrize("kind", ["agent_state", "messages_state", "custom_state"])
    def test_submits_tool_output(self, kind: str) -> None:
        """The tool output is submitted to the conversation that asked for it."""
        from langchain_core.tools import tool as lc_tool

        @lc_tool
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        function_call = MagicMock()
        function_call.type = "function_call"
        function_call.call_id = "call_abc"
        function_call.name = "add"
        function_call.arguments = '{"a": 5, "b": 8}'

        factory, mock_client, mock_openai = self._make_factory_and_openai()
        mock_openai.responses.create.side_effect = [
            self._response("resp_1", [function_call]),
            self._response("resp_2", [], "The sum is 13"),
        ]

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                tools=[add],
                state_schema=_state_schema(kind),
            )
            result = graph.invoke({"messages": [HumanMessage(content="5 + 8?")]})

        assert result["messages"][-1].content == "The sum is 13"
        call_kwargs = mock_openai.responses.create.call_args.kwargs
        assert call_kwargs["conversation"] == "conv_123"
        assert call_kwargs["input"] == [
            {"call_id": "call_abc", "output": "13", "type": "function_call_output"}
        ]

    @pytest.mark.parametrize("kind", ["agent_state", "messages_state", "custom_state"])
    def test_submits_mcp_approval(self, kind: str) -> None:
        """The approval is submitted to the conversation that asked for it."""
        from langgraph.checkpoint.memory import InMemorySaver

        from langchain_azure_ai.agents._v2.prebuilt.tools import MCPTool

        approval_request = MagicMock()
        approval_request.type = "mcp_approval_request"
        approval_request.id = "approval_req_444"
        approval_request.server_label = "github"
        approval_request.name = "delete_repo"
        approval_request.arguments = "{}"

        factory, mock_client, mock_openai = self._make_factory_and_openai()
        mock_openai.responses.create.side_effect = [
            self._response("resp_1", [approval_request]),
            self._response("resp_2", [], "Deleted"),
        ]

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                tools=[
                    MCPTool(
                        server_label="github",
                        server_url="https://example.com/mcp",
                        require_approval="always",
                    )
                ],
                state_schema=_state_schema(kind),
                checkpointer=InMemorySaver(),
            )
            config: Any = {"configurable": {"thread_id": "thread"}}
            graph.invoke({"messages": [HumanMessage(content="Delete it")]}, config)
            result = graph.invoke(Command(resume=True), config)

        assert result["messages"][-1].content == "Deleted"
        call_kwargs = mock_openai.responses.create.call_args.kwargs
        assert call_kwargs["conversation"] == "conv_123"
        assert call_kwargs["input"] == [
            {
                "approval_request_id": "approval_req_444",
                "approve": True,
                "type": "mcp_approval_response",
            }
        ]

    @pytest.mark.parametrize("kind", ["agent_state", "messages_state", "custom_state"])
    def test_reuses_conversation_across_turns(self, kind: str) -> None:
        """A second turn on the same thread continues the same conversation."""
        from langgraph.checkpoint.memory import InMemorySaver

        factory, mock_client, mock_openai = self._make_factory_and_openai()
        mock_openai.responses.create.side_effect = [
            self._response("resp_1", [], "Hi Bob"),
            self._response("resp_2", [], "Your name is Bob"),
        ]

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                state_schema=_state_schema(kind),
                checkpointer=InMemorySaver(),
            )
            config: Any = {"configurable": {"thread_id": "thread"}}
            graph.invoke({"messages": [HumanMessage(content="I'm Bob")]}, config)
            graph.invoke({"messages": [HumanMessage(content="My name?")]}, config)

        mock_openai.conversations.create.assert_called_once_with()
        conversations = [
            call.kwargs["conversation"]
            for call in mock_openai.responses.create.call_args_list
        ]
        assert conversations == ["conv_123", "conv_123"]

    def test_keeps_custom_state_fields(self) -> None:
        """The fields of the custom schema are still part of the graph state."""
        factory, mock_client, mock_openai = self._make_factory_and_openai()
        mock_openai.responses.create.return_value = self._response(
            "resp_1", [], "Hi Bob"
        )

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                state_schema=_state_schema("custom_state"),
            )
            result = graph.invoke(
                {"messages": [HumanMessage(content="Hi")], "user_name": "Bob"}
            )

        assert result["user_name"] == "Bob"
        assert result["azure_ai_agents_conversation_id"] == "conv_123"

    @pytest.mark.parametrize("subclass_of", ["AgentState", "AgentServiceAgentState"])
    def test_keeps_annotation_of_declared_field(self, subclass_of: str) -> None:
        """A field the custom schema declares keeps its own annotation."""
        from typing import Annotated

        from langchain.agents import AgentState
        from langchain.agents.middleware.types import PrivateStateAttr
        from langgraph.checkpoint.memory import InMemorySaver
        from typing_extensions import NotRequired

        from langchain_azure_ai.agents._v2.base import AgentServiceAgentState

        class PrivateConversationState(AgentState):
            azure_ai_agents_conversation_id: NotRequired[
                Annotated[Optional[str], PrivateStateAttr]
            ]

        class PrivateConversationServiceState(AgentServiceAgentState):
            azure_ai_agents_conversation_id: NotRequired[  # type: ignore[misc]
                Annotated[Optional[str], PrivateStateAttr]
            ]

        factory, mock_client, mock_openai = self._make_factory_and_openai()
        mock_openai.responses.create.return_value = self._response(
            "resp_1", [], "Hi Bob"
        )

        with patch.object(factory, "_initialize_client", return_value=mock_client):
            graph = factory.create_prompt_agent(
                name="test-agent",
                model="gpt-4.1",
                instructions="Be helpful.",
                state_schema=(
                    PrivateConversationState
                    if subclass_of == "AgentState"
                    else PrivateConversationServiceState
                ),
                checkpointer=InMemorySaver(),
            )
            config: Any = {"configurable": {"thread_id": "thread"}}
            graph.invoke({"messages": [HumanMessage(content="I'm Bob")]}, config)
            result = graph.invoke({"messages": [HumanMessage(content="Hi")]}, config)

        output_fields = graph.get_output_jsonschema()["properties"]
        assert "azure_ai_agents_conversation_id" not in result
        assert "azure_ai_agents_conversation_id" not in output_fields
        mock_openai.conversations.create.assert_called_once_with()


# ---------------------------------------------------------------------------
# Tests for _get_input_from_state
# ---------------------------------------------------------------------------


class TestGetInputFromState:
    """Tests for the _get_input_from_state helper."""

    def test_returns_last_message(self) -> None:
        """Returns the last message in the messages list."""
        from langchain_azure_ai.agents._v2.base import _get_input_from_state

        msg1 = HumanMessage(content="first")
        msg2 = HumanMessage(content="second")
        state = {"messages": [msg1, msg2]}
        assert _get_input_from_state(state) is msg2  # type: ignore[type-var]

    def test_raises_when_messages_key_missing(self) -> None:
        """Raises ValueError when the state has no 'messages' key."""
        from langchain_azure_ai.agents._v2.base import _get_input_from_state

        with pytest.raises(ValueError, match="messages"):
            _get_input_from_state({"other_key": "value"})  # type: ignore[type-var]

    def test_raises_clear_error_when_messages_empty(self) -> None:
        """Raises ValueError with a descriptive message when messages is empty.

        Regression test for: create_prompt_agent gives "list index out of range" error.
        Previously this produced an unguarded ``messages[-1]`` IndexError.
        """
        from langchain_azure_ai.agents._v2.base import _get_input_from_state

        with pytest.raises(ValueError, match="at least one message"):
            _get_input_from_state({"messages": []})  # type: ignore[type-var]
