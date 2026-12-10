"""Unit tests for AzureAIOpenAIApiChatModel."""

import importlib
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest
from azure.core.credentials import AccessToken, TokenCredential
from langchain_core.messages import ChatMessage, HumanMessage, SystemMessage

from langchain_azure_ai.chat_models.openai import AzureAIOpenAIApiChatModel

# Suppress ExperimentalWarning in this file so tool-binding tests are clean.
pytestmark = pytest.mark.filterwarnings(
    "ignore::langchain_azure_ai._api.base.ExperimentalWarning"
)


@pytest.fixture()
def model() -> AzureAIOpenAIApiChatModel:
    """Create an AzureAIOpenAIApiChatModel with mocked clients."""
    with patch(
        "langchain_azure_ai.chat_models.openai._configure_openai_credential_values"
    ) as mock_configure:
        sync_client = MagicMock()
        async_client = MagicMock()
        mock_configure.return_value = (
            {"endpoint": "https://test.openai.azure.com", "model": "gpt-4o"},
            (sync_client, async_client),
        )
        m = AzureAIOpenAIApiChatModel(
            endpoint="https://test.openai.azure.com",
            credential="fake-key",
            model="gpt-4o",
        )
    return m


class TestResponsesApiInputTypeField:
    """Verify that _get_request_payload adds type: 'message' for Responses API."""

    def test_input_items_get_type_message(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """Each input dict with a role should get type='message' added."""
        messages = [
            SystemMessage(content="You are a translator."),
            HumanMessage(content="hi"),
        ]
        payload = model._get_request_payload(messages)

        assert "input" in payload
        for item in payload["input"]:
            if isinstance(item, dict) and "role" in item:
                assert item["type"] == "message"

    def test_developer_role_gets_type_message(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """ChatMessage(role='developer') should also get type='message'."""
        messages = [
            ChatMessage(role="developer", content="Translate into Italian."),
            HumanMessage(content="hi"),
        ]
        payload = model._get_request_payload(messages)

        assert "input" in payload
        assert len(payload["input"]) == 2
        for item in payload["input"]:
            assert item["type"] == "message"
        assert payload["input"][0]["role"] == "developer"
        assert payload["input"][1]["role"] == "user"

    def test_no_type_added_when_responses_api_disabled(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """When use_responses_api is False, messages should not be modified."""
        model.use_responses_api = False
        messages = [HumanMessage(content="hi")]
        payload = model._get_request_payload(messages)

        assert "messages" in payload
        assert "input" not in payload
        for msg in payload["messages"]:
            assert "type" not in msg

    def test_existing_type_not_overwritten(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """If an input item already has a type, don't overwrite it."""
        messages = [HumanMessage(content="hi")]
        payload = model._get_request_payload(messages)

        # Manually set a different type to simulate pre-existing type
        for item in payload["input"]:
            item["type"] = "custom"

        # Re-running should not overwrite
        payload2 = model._get_request_payload(messages)
        for item in payload2["input"]:
            assert item["type"] == "message"


# ---------------------------------------------------------------------------
# bind_tools: automatic request-header injection from BuiltinTool
# ---------------------------------------------------------------------------


class TestBindToolsHeaderInjection:
    """Verify bind_tools collects BuiltinTool.request_headers as extra_headers."""

    def test_no_builtin_tools_no_extra_headers(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """Non-BuiltinTool tools don't add extra_headers."""
        from langchain_azure_ai.tools.builtin import WebSearchTool

        bound = model.bind_tools([WebSearchTool()])
        # WebSearchTool has no request_headers, so extra_headers must not appear
        assert (
            bound.kwargs.get("extra_headers") is None
            or bound.kwargs.get("extra_headers") == {}
        )

    def test_image_generation_tool_injects_header(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """ImageGenerationTool with model_deployment injects the correct header."""
        from langchain_azure_ai.tools.builtin import ImageGenerationTool

        tool = ImageGenerationTool(model_deployment="my-img-deploy")
        bound = model.bind_tools([tool])
        assert bound.kwargs["extra_headers"] == {
            "x-ms-oai-image-generation-deployment": "my-img-deploy"
        }

    def test_caller_extra_headers_take_precedence(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """Explicitly passed extra_headers override tool-defined ones."""
        from langchain_azure_ai.tools.builtin import ImageGenerationTool

        tool = ImageGenerationTool(model_deployment="tool-deploy")
        bound = model.bind_tools(
            [tool],
            extra_headers={"x-ms-oai-image-generation-deployment": "override-deploy"},
        )
        assert bound.kwargs["extra_headers"][
            "x-ms-oai-image-generation-deployment"
        ] == ("override-deploy")

    def test_headers_merged_from_multiple_tools(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """Headers from multiple BuiltinTools are merged together."""
        from langchain_azure_ai.tools.builtin import CodeInterpreterTool, WebSearchTool

        class CodeToolWithHeader(CodeInterpreterTool):
            def __init__(self) -> None:
                super().__init__()
                self._request_headers = {"X-Tool-A": "a"}

        class WebSearchToolWithHeader(WebSearchTool):
            def __init__(self) -> None:
                super().__init__()
                self._request_headers = {"X-Tool-B": "b"}

        bound = model.bind_tools([CodeToolWithHeader(), WebSearchToolWithHeader()])
        headers = bound.kwargs["extra_headers"]
        assert headers["X-Tool-A"] == "a"
        assert headers["X-Tool-B"] == "b"

    def test_no_model_deployment_headers(
        self, model: AzureAIOpenAIApiChatModel
    ) -> None:
        """ImageGenerationTool without model_deployment uses model param."""
        from langchain_azure_ai.tools.builtin import ImageGenerationTool

        tool = ImageGenerationTool(model="gpt-image-1", quality="high")
        bound = model.bind_tools([tool])
        assert bound.kwargs.get("extra_headers")
        assert bound.kwargs["extra_headers"][
            "x-ms-oai-image-generation-deployment"
        ] == ("gpt-image-1")


class TestChatModelsProviderShim:
    """Verify the module-level __getattr__ shim in chat_models/__init__.py.

    Older langchain versions (e.g. 1.2.12) resolve the "azure_ai" provider by
    doing::

        module = importlib.import_module("langchain_azure_ai.chat_models")
        cls = getattr(module, "AzureAIChatCompletionsModel")

    The shim makes that lookup silently return AzureAIOpenAIApiChatModel so
    that init_chat_model("azure_ai:…") uses the new class without requiring a
    langchain upgrade.  When langchain ships the updated mapping the shim is
    automatically inert because the new mapping imports AzureAIOpenAIApiChatModel
    directly (which is in the module dict and never triggers __getattr__).
    """

    def test_old_name_redirects_to_new_class(self) -> None:
        """getattr on the old class name returns AzureAIOpenAIApiChatModel."""
        module = importlib.import_module("langchain_azure_ai.chat_models")
        cls = getattr(module, "AzureAIChatCompletionsModel")
        assert cls is AzureAIOpenAIApiChatModel

    def test_new_name_resolves_directly(self) -> None:
        """getattr on the new class name still returns AzureAIOpenAIApiChatModel."""
        module = importlib.import_module("langchain_azure_ai.chat_models")
        cls = getattr(module, "AzureAIOpenAIApiChatModel")
        assert cls is AzureAIOpenAIApiChatModel

    def test_unknown_attribute_raises(self) -> None:
        """Unknown attribute names still raise AttributeError."""
        module = importlib.import_module("langchain_azure_ai.chat_models")
        with pytest.raises(AttributeError):
            getattr(module, "NonExistentClass")


class _FakeTokenCredential(TokenCredential):
    """Offline TokenCredential that returns a static token."""

    def get_token(self, *scopes: str, **kwargs: Any) -> AccessToken:
        return AccessToken("fake-token", 9999999999)


_SERVICE_ENDPOINT = "https://res.services.ai.azure.com/openai/v1"
_PROJECT_ENDPOINT = "https://res.services.ai.azure.com/api/projects/proj"


def _client_kwargs(case: str) -> dict:
    if case == "endpoint_key_api_version":
        return {
            "endpoint": _SERVICE_ENDPOINT,
            "credential": "fake-key",
            "api_version": "2025-01-01",
        }
    if case == "endpoint_token_credential":
        return {"endpoint": _SERVICE_ENDPOINT, "credential": _FakeTokenCredential()}
    return {"project_endpoint": _PROJECT_ENDPOINT, "credential": _FakeTokenCredential()}


class TestPrebuiltClientOptions:
    """timeout, max_retries and default_headers must reach the prebuilt clients."""

    @pytest.mark.parametrize(
        "case",
        [
            "endpoint_key_api_version",
            "endpoint_token_credential",
            "project_endpoint_token_credential",
        ],
    )
    def test_client_options_are_forwarded(self, case: str) -> None:
        with patch("langchain_azure_ai._resources.AIProjectClient") as mock_project:
            mock_project.return_value.get_openai_client.return_value = openai.OpenAI(
                api_key="unused", base_url=_SERVICE_ENDPOINT
            )
            m = AzureAIOpenAIApiChatModel(
                model="gpt-4o",
                timeout=7,
                max_retries=9,
                default_headers={"X-Test": "1"},
                **_client_kwargs(case),
            )

        for client in (m.root_client, m.root_async_client):
            assert client.timeout == 7
            assert client.max_retries == 9
            assert client.default_headers["X-Test"] == "1"
            assert client.default_headers["x-ms-useragent"] == "langchain-azure-ai"

    def test_max_retries_string_is_coerced(self) -> None:
        m = AzureAIOpenAIApiChatModel(
            model="gpt-4o",
            max_retries="9",  # type: ignore[arg-type]
            **_client_kwargs("endpoint_key_api_version"),
        )
        for client in (m.root_client, m.root_async_client):
            assert client.max_retries == 9

    @pytest.mark.parametrize(
        "bad_option",
        [
            {"max_retries": [1]},
            {"max_retries": {"a": 1}},
            {"default_headers": "bad"},
            {"default_query": 123},
        ],
    )
    def test_invalid_option_types_raise_validation_error(
        self, bad_option: dict
    ) -> None:
        import pydantic

        with pytest.raises(pydantic.ValidationError):
            AzureAIOpenAIApiChatModel(
                model="gpt-4o",
                **bad_option,
                **_client_kwargs("endpoint_key_api_version"),
            )

    def test_explicit_none_timeout_wins_over_request_timeout(self) -> None:
        m = AzureAIOpenAIApiChatModel(  # type: ignore[call-arg]
            model="gpt-4o",
            timeout=None,
            request_timeout=5,
            **_client_kwargs("endpoint_key_api_version"),
        )
        assert m.request_timeout is None
        for client in (m.root_client, m.root_async_client):
            assert client.timeout != 5

    def test_api_version_query_survives_options(self) -> None:
        m = AzureAIOpenAIApiChatModel(
            model="gpt-4o",
            timeout=7,
            default_query={"foo": "bar"},
            **_client_kwargs("endpoint_key_api_version"),
        )
        for client in (m.root_client, m.root_async_client):
            assert client._custom_query["api-version"] == "2025-01-01"
            assert client._custom_query["foo"] == "bar"


_OPENAI_ENV_VARS = (
    "AZURE_AI_PROJECT_ENDPOINT",
    "FOUNDRY_PROJECT_ENDPOINT",
    "AZURE_AI_OPENAI_ENDPOINT",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_VERSION",
    "AZURE_OPENAI_DEPLOYMENT_NAME",
    "LC_OUTPUT_VERSION",
    "OPENAI_API_KEY",
    "OPENAI_API_BASE",
    "OPENAI_BASE_URL",
    "OPENAI_PROXY",
)


async def _capture_dispatch_paths(model: AzureAIOpenAIApiChatModel) -> list[str]:
    """Capture sync and async request paths via a non-retryable mock HTTP response."""
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(404, json={"error": {"message": "stop"}}, request=request)

    with httpx.Client(transport=httpx.MockTransport(respond)) as sync_http:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as async_http:
            sync_client = model.root_client.with_options(http_client=sync_http)
            async_client = model.root_async_client.with_options(http_client=async_http)
            model.root_client = sync_client
            model.client = sync_client.chat.completions
            model.root_async_client = async_client
            model.async_client = async_client.chat.completions

            with pytest.raises(openai.NotFoundError):
                model.invoke([HumanMessage(content="hi")])
            with pytest.raises(openai.NotFoundError):
                await model.ainvoke([HumanMessage(content="hi")])

    return paths


class TestUseResponsesApiSelection:
    """Verify sync/async API routing for omitted and explicit use_responses_api."""

    @pytest.mark.parametrize(
        ("kwargs", "expected_path"),
        [
            (
                {"endpoint": _SERVICE_ENDPOINT, "credential": "fake-key"},
                "/openai/v1/chat/completions",
            ),
            (
                {"endpoint": _SERVICE_ENDPOINT, "credential": _FakeTokenCredential()},
                "/openai/v1/responses",
            ),
            (
                {
                    "endpoint": _SERVICE_ENDPOINT,
                    "credential": _FakeTokenCredential(),
                    "use_responses_api": False,
                    "output_version": "responses/v1",
                },
                "/openai/v1/chat/completions",
            ),
            (
                {
                    "endpoint": _SERVICE_ENDPOINT,
                    "credential": _FakeTokenCredential(),
                    "use_responses_api": None,
                },
                "/openai/v1/chat/completions",
            ),
            (
                {
                    "endpoint": _SERVICE_ENDPOINT,
                    "credential": "fake-key",
                    "output_version": "responses/v1",
                },
                "/openai/v1/responses",
            ),
            (
                {
                    "endpoint": _SERVICE_ENDPOINT,
                    "credential": "fake-key",
                    "use_responses_api": True,
                },
                "/openai/v1/responses",
            ),
        ],
        ids=[
            "direct_key_omitted",
            "prebuilt_entra_omitted",
            "explicit_false_overrides_prebuilt_and_hint",
            "prebuilt_explicit_none_without_hint",
            "direct_key_omitted_with_hint",
            "direct_key_explicit_true",
        ],
    )
    async def test_api_routing(
        self,
        monkeypatch: pytest.MonkeyPatch,
        kwargs: dict[str, Any],
        expected_path: str,
    ) -> None:
        for var in _OPENAI_ENV_VARS:
            monkeypatch.delenv(var, raising=False)

        model = AzureAIOpenAIApiChatModel(model="gpt-4o", **kwargs)
        assert await _capture_dispatch_paths(model) == [expected_path, expected_path]
