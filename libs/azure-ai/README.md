# langchain-azure-ai

This package integrates Microsoft Foundry with LangChain, LangGraph, and Deep Agents. For setup and examples, see the [Microsoft Foundry development guide](https://aka.ms/azureai/langchain).

## Start here

| I want to... | Start with |
| --- | --- |
| Call Microsoft Foundry models from LangChain, LangGraph, or Deep Agents | [Model quick start](#calling-microsoft-foundry-models) and [development guide](https://aka.ms/azureai/langchain) |
| Ask typed questions with Decision models | [Decision models quick start](#decision-models) |
| Host an existing compiled graph on Azure | [LangGraph-to-Foundry migration guide](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-ai/docs/hosting/host-langgraph-on-foundry.md), [hosting guide](https://learn.microsoft.com/azure/foundry/how-to/develop/langchain-hosted-agents), and [configuration-driven sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/responses/09_run/README.md) |
| Find deployable examples of hosted-agent features | [Hosted-agent sample chooser](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/README.md#start-here) |
| Branch, rewind, or regenerate from a completed response | [Branching sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/responses/13_branching/README.md) |
| Access agents on Microsoft Foundry Agent Service | [Agent Service quick start](#accessing-agents-on-microsoft-foundry-agent-service) |
| Apply guardrails or use Foundry tools | [Content Safety](#applying-content-safety-guardrails-via-middleware) and [Microsoft Foundry Tools](#using-microsoft-foundry-tools) |
| Trace graph, model, and tool calls | [Application Insights tracing](#tracing-with-azure-application-insights) |
| Persist graph state | [FoundryCheckpointSaver backed by Foundry State Store](#persisting-graph-state) or [Azure Cosmos DB checkpointer](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-cosmosdb/README.md#langgraph-checkpointer) |
| Store long-term memory across threads | [Foundry Memory (experimental)](#storing-long-term-memory-with-foundry-memory) or [Azure Cosmos DB store](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-cosmosdb/README.md#langgraph-store-long-term-memory) |

## Installation

```bash
pip install -U langchain-azure-ai
```

For using tools, including Azure AI Document Intelligence, Azure AI Text Analytics for Health, or Azure LogicApps, please install the extras `tools`:

```bash
pip install -U langchain-azure-ai[tools]
```

For using tracing capabilities with OpenTelemetry, you need to add the extras `opentelemetry`:

```bash
pip install -U langchain-azure-ai[opentelemetry]
```

For hosting LangGraph agents with the Responses or Invocations protocol,
install the `hosting` extra:

```bash
pip install -U langchain-azure-ai[hosting]
```

If you are transitioning from Microsoft Foundry classic and you need access to deprecated classes, use `[v1]` extra.

```bash
pip install -U langchain-azure-ai[v1]
```

## Quick Start with langchain-azure-ai

The `langchain-azure-ai` package connects LangChain, LangGraph, and Deep Agents applications to Microsoft Foundry models, agents, tools, and services.

This package includes:

* **Calling Microsoft Foundry models:** use the [chat model integrations](https://github.com/langchain-ai/langchain-azure/tree/main/libs/azure-ai/langchain_azure_ai/chat_models) via the [Responses API](#responses-api), [Chat Completions API](#chat-completions-api), or [Anthropic Messages API](#anthropic-messages-api), or use [Decision models](#decision-models) (`langchain_azure_ai.decisions`).
* **Accessing agents on Microsoft Foundry Agent Service:** use [Foundry prompt agents](https://github.com/langchain-ai/langchain-azure/tree/main/libs/azure-ai/langchain_azure_ai/agents) as nodes in your graph.
* **Applying Content Safety guardrails via middleware:** check agent, model, and tool inputs and outputs with [Microsoft Foundry Content Safety](https://github.com/langchain-ai/langchain-azure/tree/main/libs/azure-ai/langchain_azure_ai/agents/middleware).
* **Hosting LangGraph agents on Microsoft Foundry (server):** serve your own [LangGraph agents on Microsoft Foundry](https://github.com/langchain-ai/langchain-azure/tree/main/libs/azure-ai/langchain_azure_ai/agents/hosting) through Responses or Invocations HTTP endpoints.
* **Storing long-term memory:** capture and retrieve cross-session memories with [Foundry Memory (experimental)](#storing-long-term-memory-with-foundry-memory).
* **Using Microsoft Foundry Tools:** load managed project tools with `AzureAIProjectToolbox` or call Azure services such as Content Understanding and Document Intelligence with [Microsoft Foundry Tools](https://github.com/langchain-ai/langchain-azure/tree/main/libs/azure-ai/langchain_azure_ai/tools).
* **Searching documents (vector store):** index and search documents with [Azure AI Search](https://github.com/langchain-ai/langchain-azure/tree/main/libs/azure-ai/langchain_azure_ai/vectorstores).

For more details and tutorials, see the [Microsoft Foundry development guide](https://aka.ms/azureai/langchain).

<a id="microsoft-foundry-models"></a>

### Calling Microsoft Foundry models

Prefer Microsoft Entra ID authentication with `DefaultAzureCredential`.
For local development, sign in with `az login`.

#### Responses API

Call a Microsoft Foundry model using the Responses API:

> [!NOTE]
> LangGraph agents manage conversation history in their state.
> We recommend `store=False` to disable model-side response storage for these agents.
> For direct model calls, your code can manage history by passing prior messages,
> or use `store=True` with `previous_response_id` to continue a conversation
> using model-side storage.

```python
from azure.identity import DefaultAzureCredential
from langchain_azure_ai.chat_models import AzureAIOpenAIApiChatModel
from langchain_core.messages import HumanMessage, SystemMessage

model = AzureAIOpenAIApiChatModel(
    endpoint="https://{your-resource-name}.services.ai.azure.com/openai/v1",
    credential=DefaultAzureCredential(),
    model="gpt-5",  # your model deployment name
    use_responses_api=True,
    store=False,  # Disable model-side response storage.
)

messages = [
    SystemMessage(
      content="Translate the following from English into Italian"
    ),
    HumanMessage(content="hi!"),
]

model.invoke(messages).pretty_print()
```

```output
================================== Ai Message ==================================
Ciao!
```

You can also use built-in tools with the Responses API:

```python
from langchain_azure_ai.tools.builtin import ImageGenerationTool

model_with_image_gen = model.bind_tools([ImageGenerationTool(model="gpt-image-1.5", size="1024x1024")])
result = model_with_image_gen.invoke(
    "Generate an image based on the following description: A futuristic cityscape at sunset with flying cars and neon lights."
)
```

#### Chat Completions API

> [!NOTE]
> For new apps, consider building on the **Responses API** instead of Chat Completions.

Call an OpenAI-compatible Foundry model using the Chat Completions API:

```python
from langchain_azure_ai.chat_models import AzureAIOpenAIApiChatModel

model = AzureAIOpenAIApiChatModel(
    endpoint="https://{your-resource-name}.services.ai.azure.com/openai/v1",
    credential="your-api-key",
    model="Mistral-Large-3",  # your model deployment name
    use_responses_api=False,
)

model.invoke("Translate 'hi!' from English into Italian.").pretty_print()
```

#### Anthropic Messages API

Use `AzureAIAnthropicChatModel` to call Claude models deployed in Microsoft
Foundry through the `/anthropic` endpoint with Microsoft Entra ID or API key
authentication:

```python
from azure.identity import DefaultAzureCredential
from langchain_azure_ai.chat_models import AzureAIAnthropicChatModel

model = AzureAIAnthropicChatModel(
    endpoint="https://{your-resource-name}.services.ai.azure.com",
    credential=DefaultAzureCredential(),
    model="claude-sonnet-4-6",  # your Claude deployment name
)

model.invoke("Translate 'hi!' from English into Italian.").pretty_print()
```

You can pass `project_endpoint` instead of `endpoint` to resolve the resource
URL automatically. When both are omitted, `AzureAIAnthropicChatModel` checks
`AZURE_AI_PROJECT_ENDPOINT`, then `FOUNDRY_PROJECT_ENDPOINT`, then
`ANTHROPIC_FOUNDRY_RESOURCE` (a bare resource name such as `my-resource`; pass full URLs via `endpoint`).
When `credential` is omitted, it defaults to `DefaultAzureCredential()` and
ignores `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`; for API key authentication,
pass `credential="<your-api-key>"` with `endpoint` (do not use `init_chat_model("azure_ai:...")`).

#### Decision models

Ask typed `Noul`, `Choice`, and `Score` questions about a state with
`langchain-azure-ai>=1.4.1`:

* **Microsoft Decision models (System One API):** use
  `AzureAIMicrosoftDecisionsClassifier` with a compatible Microsoft Decision
  deployment.
* **Azure OpenAI Decisions API (experimental):** use
  `AzureAIOpenAIApiDecisionsClassifier` with a model deployment that supports
  the Decisions API.

Both implement LangChain's `BaseDecisionModel` interface, accept
`project_endpoint` or `endpoint`, and default to `DefaultAzureCredential()`.

```python
from azure.identity import DefaultAzureCredential
from langchain_azure_ai.decisions import AzureAIMicrosoftDecisionsClassifier, Noul

decisions = AzureAIMicrosoftDecisionsClassifier(
    endpoint="https://{your-resource-name}.services.ai.azure.com",
    credential=DefaultAzureCredential(),
    model="your-microsoft-decision-deployment",  # your deployment name
)

answer = decisions.invoke({
    "state": "Please refund the duplicate charge.",
    "questions": {"refund": Noul(instructions="Is a refund requested?")},
})
print(answer.nouls["refund"].noul)  # probability that a refund is requested
```

For an Azure OpenAI Decisions deployment, swap in
`AzureAIOpenAIApiDecisionsClassifier` with an `/openai/v1` endpoint (or
`project_endpoint`):

```python
from azure.identity import DefaultAzureCredential
from langchain_azure_ai.decisions import AzureAIOpenAIApiDecisionsClassifier, Noul

decisions = AzureAIOpenAIApiDecisionsClassifier(
    endpoint="https://{your-resource-name}.services.ai.azure.com/openai/v1",
    credential=DefaultAzureCredential(),
    model="your-decisions-deployment",  # your Decisions model deployment name
)

answer = decisions.invoke({
    "state": "Please refund the duplicate charge.",
    "questions": {"refund": Noul(instructions="Is a refund requested?")},
})
print(answer.nouls["refund"].noul)  # probability that a refund is requested
```

For API concepts and prerequisites, see the
[Microsoft Decision model guide](https://learn.microsoft.com/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)
and the
[Azure OpenAI Decisions API documentation](https://learn.microsoft.com/azure/foundry/openai/how-to/decisions).

#### Embeddings

Generate embeddings for search and retrieval using an embedding model deployment:

```python
from azure.identity import DefaultAzureCredential
from langchain_azure_ai.embeddings import AzureAIOpenAIApiEmbeddingsModel

embeddings = AzureAIOpenAIApiEmbeddingsModel(
    endpoint="https://{your-resource-name}.services.ai.azure.com/openai/v1",
    credential=DefaultAzureCredential(),
    model="text-embedding-3-small",  # your embedding model deployment name
)

query_vector = embeddings.embed_query("What is Microsoft Foundry?")
document_vectors = embeddings.embed_documents(
    ["Microsoft Foundry helps you build AI applications."]
)
```

<a id="microsoft-foundry-agent-service"></a>

### Accessing agents on Microsoft Foundry Agent Service

Create or reference a Microsoft Foundry prompt agent and add it as a LangGraph node.
`AgentServiceFactory` (including `get_agent_node`) currently supports Foundry prompt
agents only. To invoke a deployed Foundry hosted agent from Python, use
`AIProjectClient.get_openai_client(agent_name="<agent-name>")` with
`azure-ai-projects>=2.3.0`.

For local development, install the package and sign in:

```bash
pip install -U langchain-azure-ai
az login
```

Using `create_prompt_agent(..., trace=True)` also requires the `opentelemetry` extra.

Set your project endpoint and model deployment name. This creates a version
of `my-echo-agent` in your project:

```python
from azure.identity import DefaultAzureCredential
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langchain_azure_ai.agents import AgentServiceAgentState, AgentServiceFactory
from langchain_azure_ai.utils.agents import pretty_print

factory = AgentServiceFactory(
    project_endpoint="https://{your-resource-name}.services.ai.azure.com/api/projects/{your-project}",
    credential=DefaultAzureCredential()
)

echo_node = factory.create_prompt_agent_node(
    name="my-echo-agent",
    model="gpt-4.1",  # your model deployment name
    instructions="Always reply with the opposite of what the user says.",
)
```

Agent Service nodes run in Microsoft Foundry but can be added to any graph whose state schema has the fields of `AgentServiceAgentState`:

```python
graph = StateGraph(AgentServiceAgentState)
graph.add_node("expert_node", echo_node)
graph.add_edge(START, "expert_node")
graph.add_edge("expert_node", END)
```

Use the graph as usual:

```python
agent = graph.compile()
messages = [HumanMessage(content="I'm a genius and I love programming!")]
response = agent.invoke({"messages": messages})

pretty_print(response)
```

```output
================================ Human Message =================================

I'm a genius and I love programming!
================================== Ai Message ==================================
Name: my-echo-agent

You're not a genius and you don't love programming!
```

### Applying Content Safety guardrails via middleware

Pass Content Safety middleware to LangChain's `create_agent` or Deep Agents'
`create_deep_agent`. This example uses `create_agent`:

```python
from langchain.agents import create_agent
from langchain_azure_ai.agents.middleware import AzureContentSafetyPolicyMiddleware

agent = create_agent(
    model=model,
    middleware=[
        AzureContentSafetyPolicyMiddleware(
            policy_id="your-guardrail-id",
            endpoint="https://your-resource.cognitiveservices.azure.com",
        )
    ],
)
```

This preview integration requires `azure-ai-contentsafety>=1.1.0b1`. It submits agent and model input/output and tool arguments/results to the service; the guardrail policy controls each intervention point. The same text may be checked at both agent and model boundaries. A blocked policy verdict raises `ContentSafetyViolationError`; allowed transformations are applied, and non-blocking findings are available via `get_content_safety_annotations`. Agent/model hooks screen text; tool hooks screen JSON-encoded arguments and results. See the [runnable example](https://github.com/langchain-ai/langchain-azure/blob/main/samples/unified-moderation/basic_usage.py).

### Hosting LangGraph agents on Microsoft Foundry

These hosts accept compiled LangGraph graphs, including those returned by
LangChain's `create_agent` and Deep Agents' `create_deep_agent`. For a complete
Deep Agents example, see the [Deep Agents hosting sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/responses/12_deep_agents/README.md).

> [!TIP]
> To choose between Responses and Invocations, see
> [Which protocol should I use?](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/hosted-agents#which-protocol-should-i-use).

For local testing, set the variables your graph needs in the shell that starts
the runner or load them in your application. The runner ignores `env` in
`langgraph.json`. If your graph has no Foundry dependencies, you can start the
local host without a Foundry project or model deployment. See the [local
runtime prerequisites](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-ai/docs/hosting/langgraph-to-foundry/02-run-locally.md#before-you-start)
for graphs that use Foundry models or other Foundry services.

#### Responses protocol

**Already have a compiled LangGraph graph?** Keep its implementation,
model, and tools. Point `langgraph.json` at its exported graph, as shown
in the [Responses run-entrypoint sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/responses/09_run/README.md),
then launch it from the directory containing that configuration:

```bash
pip install -U "langchain-azure-ai[hosting]"
python -m langchain_azure_ai.agents.hosting.run --protocol responses
```

- **Why host on Microsoft Foundry:** See the [Hosting your LangGraph application on Microsoft Foundry Agents blog post](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/hosting-your-langgraph-application-on-microsoft-foundry-agents/4573342) for an overview of the benefits and architecture.
- **Migrating an existing graph:** Follow the step-by-step [LangGraph-to-Foundry migration guide](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-ai/docs/hosting/host-langgraph-on-foundry.md).
- **New or migrated agents:** Follow the [LangGraph hosting guide](https://learn.microsoft.com/azure/foundry/how-to/develop/langchain-hosted-agents), the [hosted-agent samples](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/README.md#start-here), and the [Foundry LangGraph samples](https://github.com/microsoft-foundry/foundry-samples/tree/main/samples/python/hosted-agents/langgraph) for prerequisites, local requests, and Azure deployment.

You can also host the graph directly from Python, as shown below:

```python
from langchain_azure_ai.agents.hosting import ResponsesHostServer

graph = build_my_graph()  # returns a compiled LangGraph graph

if __name__ == "__main__":
    ResponsesHostServer(graph).run()
```

`ResponsesHostServer` serves the OpenAI Responses-style `/responses` endpoint.
The graph's input state must include a `messages` field.
It supports JSON and streaming responses, background execution, conversation
steering, and human-in-the-loop interrupts.

Conversation steering (`steerable_conversations=True`) and crash recovery
(`resilient_background=True`) are experimental and emit feature-level
`ExperimentalWarning` warnings when enabled.

For current feature support and configuration combinations, see the
[Responses hosting overview](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-ai/docs/hosting/responses.md).

The Responses host uses one conversation-state source per graph. The policy depends on whether the hosted graph has a LangGraph checkpointer:

| Graph configuration | Conversation source | Graph input on later turns |
|---|---|---|
| Graph compiled with a checkpointer | LangGraph checkpoint state keyed by the conversation/thread ID and, when available, the platform-provided user partition key | Current request input only |
| Graph without a checkpointer | Responses transcript history from the underlying response provider | Prior Responses history plus current input |

Checkpointed multi-turn conversations use an explicit `conversation.id`
or run with `steerable_conversations=True`. Both modes are linear and preserve
the latest LangGraph checkpoint for subsequent turns.

**[Experimental] Response branching:** Enable `enable_response_branching=True`
with a history-preserving checkpointer to branch from a completed response
using `previous_response_id`. Enabling it emits an `ExperimentalWarning`. See the
[branching sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/responses/13_branching/README.md)
for branching, rewind, regeneration, and setup requirements.

#### Invocations protocol

Use `InvocationsHostServer` to serve your graph through the `/invocations` endpoint:

```python
from langchain_azure_ai.agents.hosting import InvocationsHostServer

graph = build_my_graph()  # returns a compiled LangGraph graph

if __name__ == "__main__":
    InvocationsHostServer(graph).run()
```

To launch with `langgraph.json`, use `--protocol invocations`.

`InvocationsHostServer` also supports background execution, conversation steering,
and human-in-the-loop interrupts. Enable `resilient_background=True` for durable
background turns, or `steerable_conversations=True` to let a new turn supersede an
active turn in the same `agent_session_id`. Resilient background execution requires
a LangGraph checkpointer; use a durable checkpointer for hosted production
deployments.

Steering and durable background recovery are experimental and emit feature-level
`ExperimentalWarning` warnings when enabled.

See the [Invocations hosting overview](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-ai/docs/hosting/invocations.md) for
configuration, request formats, polling, cancellation, and interrupt handling, and the
[Invocations run-entrypoint sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/invocations/03_run/README.md)
for setup and deployment.

<a id="durable-graph-state"></a>

### Persisting graph state

Use `FoundryCheckpointSaver` to persist LangGraph runtime state, including
checkpoints and pending writes, in **Foundry State Store** so a hosted graph
can resume across turns and container restarts. It is an async-only
checkpointer, separate from the Responses transcript store.
Compile the graph with the saver and keep its async context open for the
host's lifetime:

```python
from langchain_azure_ai.agents.hosting import (
  FoundryCheckpointSaver,
  ResponsesHostServer,
)


async def main() -> None:
  async with FoundryCheckpointSaver() as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)
    await ResponsesHostServer(graph).run_async()
```

Locally, `FoundryCheckpointSaver` uses files under
`~/.agentserver/state_stores`. Set `AGENTSERVER_STATE_ROOT` to choose another
state root. Reuse that directory and the same conversation/thread ID across
local restarts. These files stay on the local machine.

Foundry-hosted agents use **Foundry State Store** with container protocol
`2.0.0`, which supplies the hosted request context. See
[storage choices](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-ai/docs/hosting/responses.md#storage-choices) for the separate
roles of graph checkpoints, conversation references, and response storage.

For an end-to-end example that selects an in-memory saver locally and
`FoundryCheckpointSaver` when hosted, see the
[workflow sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/responses/05_workflows/README.md).
If you want database-backed checkpoints, use the async `CosmosDBSaver` in the
[Cosmos DB hosting guidance](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-cosmosdb/README.md#host-a-persistent-langgraph-agent-on-azure).
Both hosts invoke graphs asynchronously, so `CosmosDBSaverSync` is not
compatible. Cross-thread long-term memory is a separate concern; use a
[Foundry Memory store](#storing-long-term-memory-with-foundry-memory) or a
[LangGraph store](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-cosmosdb/README.md#langgraph-store-long-term-memory)
rather than a checkpointer for that purpose.


### Storing long-term memory with Foundry Memory

Use `AzureAIMemoryMiddleware` (experimental) to extract memories from agent
turns into an existing Microsoft Foundry Memory store and expose a matching
retrieval tool to the agent:

```python
from azure.identity import DefaultAzureCredential
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_azure_ai.agents.middleware import AzureAIMemoryMiddleware

memory_middleware = AzureAIMemoryMiddleware(
    project_endpoint="https://{your-resource-name}.services.ai.azure.com/api/projects/{your-project}",
    credential=DefaultAzureCredential(),
    store_name="my-memory-store",
    scope="user:123",
    roles=["user", "assistant"],
)

agent = create_agent(
    model=init_chat_model("azure_ai:gpt-5"),
    tools=[memory_middleware.get_retriever_tool()],
    middleware=[memory_middleware],
)
```

`memory_middleware.get_retriever_tool()` does not forward a custom `credential`
from `AzureAIMemoryMiddleware`. When you do not use `DefaultAzureCredential`,
pass `memory_middleware.get_retriever_tool(credential=...)`.

To query a Foundry Memory store directly as a LangChain retriever, use
`AzureAIMemoryRetriever` (experimental) standalone or obtain a history-bound
retriever from `AzureAIMemoryChatMessageHistory`:

```python
from azure.identity import DefaultAzureCredential
from langchain_azure_ai.retrievers import AzureAIMemoryRetriever

retriever = AzureAIMemoryRetriever(
    project_endpoint="https://{your-resource-name}.services.ai.azure.com/api/projects/{your-project}",
    credential=DefaultAzureCredential(),
    store_name="my-memory-store",
    scope="user:123",
    k=5,
)
docs = retriever.invoke("What are my preferences?")
```

Create the memory store in your Foundry project before use. See the
[Foundry Memory sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/foundry-memory/README.md)
for an end-to-end multi-session example.

<a id="auto-tracing-to-azure-application-insights"></a>

### Tracing with Azure Application Insights

To trace your LangChain, LangGraph, or Deep Agents applications with Azure Application Insights, first install the OpenTelemetry extras:

```bash
pip install -U langchain-azure-ai[opentelemetry]
```

Then enable auto tracing in your application. Every `BaseCallbackManager` and LangGraph callback manager created after this call will automatically include the Azure tracer:

```python
from langchain_azure_ai.callbacks.tracers import enable_auto_tracing

enable_auto_tracing(
    connection_string="<your-application-insights-connection-string>",
    auto_configure_azure_monitor=True,
    enable_content_recording=False,      # set to True to capture message payloads
    provider_name="azure.ai.openai",
    trace_all_langgraph_nodes=True,
)
```

For a complete end-to-end example, see [`samples/enable_auto_tracing_appinsights.py`](https://github.com/langchain-ai/langchain-azure/blob/main/samples/enable_auto_tracing_appinsights.py).

`thread_id` correlates conversations via `gen_ai.conversation.id`, but does not
link separate executions as parent and child spans, and the tracer does not
implicitly parent detached `asyncio.create_task` work from prior callback state.
Pass the parent call's runnable config to nested calls to carry LangChain run
ancestry. For detached work, use an application-owned parent span: call
OpenTelemetry's `propagate.inject` while that span is current, then pass
`traceparent` and optional `tracestate` in the worker's runnable metadata. See
the [async propagation sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/async_trace_propagation_stress_test.py).

#### Choosing which LangGraph nodes to trace

| How you enable tracing | How the tracer selects `trace_all_langgraph_nodes` |
| --- | --- |
| `enable_auto_tracing()` creates a tracer | An explicit `True` or `False` wins. Otherwise it reads `AZURE_TRACING_ALL_LANGGRAPH_NODES`, defaulting to `True`. |
| You construct `AzureAIOpenTelemetryTracer` directly | The constructor defaults to `False` and ignores that environment variable. |
| `enable_auto_tracing(tracer=existing)` | The supplied tracer keeps its settings. Other arguments to this call are ignored. |

Calling `enable_auto_tracing()` again while it is active leaves the tracer unchanged.

`AzureAIOpenTelemetryTracer` uses `otel_trace` metadata, including inherited
values, to decide whether to create an `invoke_agent` span for a chain or
LangGraph node. Regardless of the value of `trace_all_langgraph_nodes`,
`otel_trace=True` creates the span and `otel_trace=False` skips it. This
setting takes precedence over the filters below.

For example, use
`graph.add_node("worker", worker, metadata={"otel_trace": False})` to omit the
worker span. If this worker is directly under a traced graph and passes its
runnable config to a chat model and then a tool, both spans attach to the
graph when the chat finishes before the tool starts. If the graph's most
recent chat is still active, the tool can attach to that chat instead.

For filtering, the tracer takes the first nonempty value from the callback
name, `langgraph_node`, `agent_name`, and `agent_type`, in that order. It
chooses the span's display name separately. For example, a callback named
`LangGraph` can display an inherited `agent_name` containing `Middleware.`
without triggering the middleware filter.

Without an `otel_trace` override, the rules depend on the mode.

- **Enabled** keeps nodes except `__start__` (unless `ignore_start_node=False`),
  runs whose filtering name contains `Middleware.`, and runs with
  `otel_agent_span=False`.
- **Disabled** skips `__start__` first. Then `otel_agent_span=True` or `False`
  explicitly keeps or skips the span. Otherwise the tracer skips runs whose
  filtering name contains `Middleware.` and applies the compatibility filters.

With the default `compat_create_agent_filtering=True`, disabled mode keeps
root runs, runs with nonempty `agent_name` or `agent_type` metadata (including
inherited values), and runs whose filtering name is `LangGraph`. This last
rule also keeps a node named `LangGraph` when its callback name matches its
label. For remaining runs, the tracer skips callbacks named after their node
and `should_continue` callbacks on labeled nodes other than `coordinator`.
It keeps the rest. Setting `compat_create_agent_filtering=False` bypasses
only these compatibility filters.

<a id="microsoft-foundry-tools"></a>

### Using Microsoft Foundry Tools

Use `AzureAIProjectToolbox` (experimental) to load tools and skills from a
managed Microsoft Foundry Toolbox over MCP. Install `langchain-mcp-adapters`
before use:

```bash
pip install -U langchain-mcp-adapters
```

```python
from langchain_azure_ai.tools import AzureAIProjectToolbox

toolbox = AzureAIProjectToolbox(
    project_endpoint="https://{your-resource-name}.services.ai.azure.com/api/projects/{your-project}",
    toolbox_name="my-toolbox",
)
tools = await toolbox.get_tools()
```

You can also pin a specific `toolbox_version`, inspect approval requirements
with `get_tools_requiring_approval()`, and load toolbox skills or resources
with `get_skills()` / `aget_skills()` and `get_resources()` / `aget_resources()`.
For example, pass toolbox skills into Deep Agents with `StateBackend`:

```python
from deepagents import create_deep_agent
from deepagents.backends import StateBackend

skill_blobs = toolbox.get_resources(scheme="skills")
skill_files = toolbox.get_skills()
agent = create_deep_agent(
    model="azure_ai:gpt-5-mini",
    backend=StateBackend(),
    skills=["/skills/"],
)
agent.invoke(
    {
        "messages": [{"role": "user", "content": "Use the loaded skills."}],
        "files": skill_files,
    }
)
```

Pass a standalone backend (such as `FilesystemBackend`) to `get_skills(backend=...)`
or `aget_skills(backend=...)` to write skill files directly into that backend.

When the `opentelemetry` extra is installed, each loading call
(`get_tools()`, `get_tools_requiring_approval()`, `get_resources()`,
`get_skills()` and their async forms) emits a `toolbox.<operation>` span on the
application's tracer provider. The span records the toolbox name and version,
the returned item count (`azure.ai.toolbox.item_count`) and the outcome
(`azure.ai.toolbox.outcome`: `success`, `error`, or `consent_required` when the
toolbox needs OAuth consent). Failed loads also set `error.type`. Resource
contents, credentials, consent URLs and error messages are not recorded.

See the [Foundry Toolbox sample](https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/responses/04_foundry_toolbox/README.md).

Use tools from Azure AI services as LangChain tools via `AzureAIServicesToolkit`. Available tools include Azure AI Content Understanding, Document Intelligence, Image Analysis, Text Analytics for Health, and more.

Azure AI Content Understanding is also available as a document loader via `AzureAIContentUnderstandingLoader`. See the [Content Understanding loader notebook](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-ai/docs/content_understanding_loader_demo.ipynb) for a full walkthrough.


## Changelog

- **1.4.3**:

  - We fixed `AzureAIOpenTelemetryTracer` to synchronize concurrent agent token usage aggregation and span tracking so parallel sibling model and child-agent completions do not lose or overwrite ancestor token totals. [#1458](https://github.com/langchain-ai/langchain-azure/pull/1458)
  - We fixed `AzureAIOpenTelemetryTracer` to isolate trace parenting across requests sharing a `thread_id` and keep LangGraph `goto` as route metadata rather than a parent override. Compatibility note: standard hosted-agent requests and calls with normal LangChain run ancestry are unaffected; only custom detached workers that previously relied on implicit tracer callback context should inject W3C trace context (`traceparent` and optional `tracestate`) into worker runnable metadata. [#1443](https://github.com/langchain-ai/langchain-azure/pull/1443)
  - We fixed `AzureAIOpenTelemetryTracer` to omit raw exception messages from exported span status descriptions when `enable_content_recording=False`, retaining `ERROR` status and `error.type`. [#1442](https://github.com/langchain-ai/langchain-azure/pull/1442)
  - We fixed `AzureAIOpenTelemetryTracer` to preserve `gen_ai.conversation.id` set by `SpanProcessor.on_start()`, honor explicit `metadata["gen_ai.conversation.id"]` overrides across chain, model, tool, and retriever spans without backfilling child IDs to parents, and propagate explicit suppression (`None` or `""`) to nested spans. [#1421](https://github.com/langchain-ai/langchain-azure/pull/1421) [#1438](https://github.com/langchain-ai/langchain-azure/pull/1438)
  - We fixed `ResponsesHostServer` and `InvocationsHostServer` to pass explicit conversation metadata instead of falling back to internal `thread_id` or response IDs for `gen_ai.conversation.id`, omitting the attribute when no conversation is present while preserving `SpanProcessor`-stamped values. [#1422](https://github.com/langchain-ai/langchain-azure/pull/1422)
  - We fixed `InvocationsHostServer` direct streaming to pass `stream_mode="messages"` only to LangGraph graphs so non-LangGraph runnables (such as `RunnableLambda`) stream without raising `TypeError`. [#1462](https://github.com/langchain-ai/langchain-azure/pull/1462) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `InvocationsHostServer` streaming to emit token events for whole `AIMessage` outputs as well as `AIMessageChunk`s, so nodes returning full messages or using non-streaming models stream text over SSE. [#1454](https://github.com/langchain-ai/langchain-azure/pull/1454) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `InvocationsHostServer` to persist terminal invocation states (`completed`, `failed`, or `cancelled`) over active states regardless of `sequence_number`, preventing recovered tasks without a local replay stream from remaining stuck in `in_progress`. [#1433](https://github.com/langchain-ai/langchain-azure/pull/1433) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `ResponsesHostServer` to restore the `CheckpointRef` saved with the completed parent response for `previous_response_id` chains without reading or writing `conversation_chain_store`, avoiding state leakage from failed or sibling turns. [#1426](https://github.com/langchain-ai/langchain-azure/pull/1426) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed Foundry Memory integrations (`AzureAIMemoryMiddleware`, `AzureAIMemoryRetriever`, `AzureAIMemoryRetrieverTool`, and `AzureAIMemoryChatMessageHistory`) to send memory update and search items with `type="message"` and extract text via `message.text` instead of stringifying content-block lists. [#1461](https://github.com/langchain-ai/langchain-azure/pull/1461) Thanks to [@nabeleon94](https://github.com/nabeleon94).
  - We fixed `AzureAIOpenAIApiChatModel` and `AzureAIOpenAIApiEmbeddingsModel` to forward `timeout` (`request_timeout`), `max_retries`, `default_headers`, and `default_query` to prebuilt OpenAI clients while preserving `x-ms-useragent` and `api-version`. [#1436](https://github.com/langchain-ai/langchain-azure/pull/1436) Thanks to [@abhishekacharya200](https://github.com/abhishekacharya200).
  - We fixed `AzureAIAnthropicChatModel` to apply `anthropic_proxy` (`ANTHROPIC_PROXY`) to synchronous and asynchronous Foundry clients, and raised the minimum `httpx` requirement to `>=0.26.0,<1`. [#1432](https://github.com/langchain-ai/langchain-azure/pull/1432) Thanks to [@abhishekacharya200](https://github.com/abhishekacharya200).
  - We fixed `AzureAITextToSpeechTool` and `AzureAISpeechToTextTool` to pass `token_credential` directly to `SpeechConfig` so Microsoft Entra ID authentication works with an endpoint. [#1437](https://github.com/langchain-ai/langchain-azure/pull/1437) Thanks to [@abhishekacharya200](https://github.com/abhishekacharya200).
  - We reduced state-store overhead in `ResponsesHostServer` by skipping `conversation_chain_store` writes for one-shot requests without `conversation`, `previous_response_id`, steering, or resilient background execution. [#1444](https://github.com/langchain-ai/langchain-azure/pull/1444) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We added Python 3.15 package classifier metadata and CI test coverage. [#1425](https://github.com/langchain-ai/langchain-azure/pull/1425)

- **1.4.2**:

  - We fixed v1 prompt agents to start a new run after a pending run finishes instead of trying to continue the ended run. [#1413](https://github.com/langchain-ai/langchain-azure/pull/1413)
  - We fixed v2 agents to return an empty assistant message for responses without content and to handle streaming responses that end with `response.incomplete`. [#1407](https://github.com/langchain-ai/langchain-azure/pull/1407)
  - We fixed client configuration to stay isolated between instances without modifying the caller's `client_kwargs` dictionary. [#1411](https://github.com/langchain-ai/langchain-azure/pull/1411)
  - We clarified the graph state schema required by v2 agent nodes and improved the error message when pending tool outputs cannot be submitted. [#1406](https://github.com/langchain-ai/langchain-azure/pull/1406)
  - We clarified Anthropic authentication, Memory retriever credentials, and Toolbox skill usage, and updated the Microsoft Decision models quick start. [#1405](https://github.com/langchain-ai/langchain-azure/pull/1405) [#1404](https://github.com/langchain-ai/langchain-azure/pull/1404)

- **1.4.1**:

  - **[NEW]** We added `AzureAIMicrosoftDecisionsClassifier` for compatible Microsoft Decision deployments on Foundry's System One API, supporting `Noul`, `Choice`, and `Score` questions, Foundry project or direct resource endpoints, API key or Microsoft Entra ID authentication, and synchronous or asynchronous calls. [#1386](https://github.com/langchain-ai/langchain-azure/pull/1386)
  - We renamed `AzureAIOpenAIApiDecisions` to `AzureAIOpenAIApiDecisionsClassifier` to align with `OpenAIClassifier` and `AzureAIMicrosoftDecisionsClassifier`. `AzureAIOpenAIApiDecisions` remains an alias at both existing import paths, and LangChain serialization keeps the original class ID so existing serialized Runnables remain loadable with either name in `allowed_objects`. [#1392](https://github.com/langchain-ai/langchain-azure/pull/1392)
  - We fixed `create_prompt_agent()` to preserve internal v2 agent conversation fields when a custom `state_schema` is supplied, keeping declared field annotations intact so tool outputs, MCP approvals, and multi-turn conversations work without subclassing `AgentServiceAgentState`. [#1401](https://github.com/langchain-ai/langchain-azure/pull/1401) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `AzureContentModerationMiddleware` and `AzureProtectedMaterialMiddleware` to split text longer than 10,000 characters into overlapping chunks and aggregate results across chunks instead of truncating at 10,000 characters. Long inputs now make one sequential service request per chunk, and `null` `codeCitations` is normalized to `[]`. [#1387](https://github.com/langchain-ai/langchain-azure/pull/1387) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `AzureContentModerationForImagesMiddleware` to send image URLs using `blob_url` (`blobUrl`) instead of the invalid `ImageData(url=...)` argument. [#1396](https://github.com/langchain-ai/langchain-azure/pull/1396) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `AzureContentModerationForImagesMiddleware` to screen standard `image` blocks and Responses `input_image` blocks in addition to `image_url` blocks, skip image blocks without extractable data or URL (including `null` `image_url`), and screen each distinct image field when a block carries multiple sources. [#1395](https://github.com/langchain-ai/langchain-azure/pull/1395) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `AzureAIOpenTelemetryTracer` to end and export `text_completion` spans for text completion LLMs that return `Generation` objects without a `message` attribute. [#1385](https://github.com/langchain-ai/langchain-azure/pull/1385) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We updated model, hosting, Anthropic, Toolbox, Memory, and Microsoft Foundry documentation and fixed broken links and demo notebooks. [#1384](https://github.com/langchain-ai/langchain-azure/pull/1384) [#1397](https://github.com/langchain-ai/langchain-azure/pull/1397) [#1399](https://github.com/langchain-ai/langchain-azure/pull/1399) [#1400](https://github.com/langchain-ai/langchain-azure/pull/1400)

- **1.4.0**:

  - **[NEW, Experimental]** We added `AzureAIOpenAIApiDecisions` for Azure OpenAI Decisions API integrations, including Foundry project endpoints and API key or Microsoft Entra ID authentication. [#1343](https://github.com/langchain-ai/langchain-azure/pull/1343)
  - We promoted `InvocationsHostServer` and `ResponsesHostServer` out of experimental status without changing their public interfaces. Conversation steering, resilient background execution, and response branching remain experimental and emit `ExperimentalWarning` when enabled. [#1373](https://github.com/langchain-ai/langchain-azure/pull/1373)
  - **[Breaking change]:** We tightened v2 agent MCP approval validation. Use boolean decisions, objects with a boolean `approve` and optional string `reason`, or the strings `"true"` and `"false"`. Other values, including previously accepted shortcuts such as `"yes"` and `"deny"`, now raise validation errors instead of being converted to approval decisions. [#1337](https://github.com/langchain-ai/langchain-azure/pull/1337) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).

    Migration tip: Replace `Command(resume="yes")` with `Command(resume=True)` and `Command(resume="deny")` with `Command(resume=False)`. To include a reason, use `Command(resume={"approve": False, "reason": "..."})`. For approval `ToolMessage` content, use `"true"` / `"false"` or a JSON string such as `'{"approve": false, "reason": "..."}'`.

  - We fixed v2 agent input and output schemas to respect LangChain middleware annotations. Compatibility note: Private fields, including `jump_to`, are now ignored in input and omitted from `invoke()` results, so callers relying on their previous exposure must update their code. These fields remain available to middleware and checkpointers, and `stream_mode="values"` still includes the full state. [#1372](https://github.com/langchain-ai/langchain-azure/pull/1372) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed v2 agents to execute every parallel function call, present every MCP approval request, and submit all corresponding outputs in order for both regular invocation and message streaming. [#1345](https://github.com/langchain-ai/langchain-azure/pull/1345) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `AzurePromptShieldMiddleware` to screen tool results before the agent model sees them, with the configured error, replace, or continue behavior. [#1377](https://github.com/langchain-ai/langchain-azure/pull/1377) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `AzureAIMemoryMiddleware` to track processed messages per thread, send each new turn without a checkpointer, and recover queued or failed updates still present in checkpointed messages after recreation. Initial history sends only the latest turn, and summarization messages are excluded. [#1347](https://github.com/langchain-ai/langchain-azure/pull/1347) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We made `ResponsesHostServer` reject `resilient_background=True` without a LangGraph checkpointer at construction, including when an existing `app` is supplied. [#1351](https://github.com/langchain-ai/langchain-azure/pull/1351)
  - We deferred optional tracing imports in v1 and v2 `AgentServiceFactory` until `create_prompt_agent(trace=True)`, so disabling tracing no longer requires the `opentelemetry` extra. Requests with tracing enabled validate these dependencies before creating a remote agent. [#1349](https://github.com/langchain-ai/langchain-azure/pull/1349)
  - We expanded the Invocations and Responses hosting references and added a guide for deploying LangGraph as a Foundry hosted agent. [#1333](https://github.com/langchain-ai/langchain-azure/pull/1333) [#1334](https://github.com/langchain-ai/langchain-azure/pull/1334) [#1268](https://github.com/langchain-ai/langchain-azure/pull/1268)

- **1.3.1**:

  - We added a hosting telemetry flag that records whether response branching is enabled. [#1307](https://github.com/langchain-ai/langchain-azure/pull/1307)
  - We fixed `AzureSearch.add_texts()` and `aadd_texts()` to upload texts supplied as generators or other one-shot iterables instead of silently returning no results. [#1330](https://github.com/langchain-ai/langchain-azure/pull/1330) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `AzureSearch.from_embeddings()` and `afrom_embeddings()` to accept constructor options without forwarding them to document uploads, while preserving supplied document keys. [#1328](https://github.com/langchain-ai/langchain-azure/pull/1328) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed Azure Search authentication to use a supplied token credential or the default Azure credential when the API key is empty or omitted. Nonempty API keys retain precedence. [#1327](https://github.com/langchain-ai/langchain-azure/pull/1327) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed Azure Search custom field names to resolve when each store is constructed, so `AZURESEARCH_FIELDS_*` settings work after import and remain consistent across synchronous and asynchronous operations. [#918](https://github.com/langchain-ai/langchain-azure/pull/918) Thanks to [@cr-sbarbouche](https://github.com/cr-sbarbouche).
  - We fixed Azure Search retriever filtering so `search_kwargs={"filter": ...}` no longer returns unfiltered results or raises `TypeError`. For 1.3.0 and earlier, use `search_kwargs={"filters": ...}` as a workaround. Passing both names now raises `ValueError`. [#1303](https://github.com/langchain-ai/langchain-azure/pull/1303) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed asynchronous Azure Search MMR searches to return an empty list when no documents match. [#817](https://github.com/langchain-ai/langchain-azure/pull/817) Thanks to [@0xDevNinja](https://github.com/0xDevNinja).
  - We fixed `AzureAIChatCompletionsModel` to send zero-valued settings such as `temperature=0` and `seed=0`, and to let per-call options override model defaults without duplicate-keyword errors. [#1269](https://github.com/langchain-ai/langchain-azure/pull/1269) Thanks to [@pcbeingused333](https://github.com/pcbeingused333).
  - We fixed `AzureAIImageAnalysisTool` construction and visual-feature handling, included `caption` and `denseCaptions` in its output, and surfaced service failures instead of returning an empty result. [#1302](https://github.com/langchain-ai/langchain-azure/pull/1302) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We fixed `AzureAIOpenTelemetryTracer` to use the retriever's run or class name for retriever spans when no serialized name is available. [#1321](https://github.com/langchain-ai/langchain-azure/pull/1321) Thanks to [@hyeonsang010716](https://github.com/hyeonsang010716).
  - We improved documentation for SDK setup, Agent Service, durable state, and hosting. [#1299](https://github.com/langchain-ai/langchain-azure/pull/1299) [#1308](https://github.com/langchain-ai/langchain-azure/pull/1308) [#1309](https://github.com/langchain-ai/langchain-azure/pull/1309) [#1315](https://github.com/langchain-ai/langchain-azure/pull/1315) [#1329](https://github.com/langchain-ai/langchain-azure/pull/1329)

- **1.3.0**:

  - **[NEW, Experimental]** We introduced opt-in response branching through `ResponsesHostServer(graph, enable_response_branching=True)`. Requests with `previous_response_id` start from the completed parent's exact saved checkpoint, creating independent siblings without advancing the shared conversation head. This requires a retained parent, a history-preserving async checkpointer, steering disabled, and no externally supplied `app`; paused-parent branching is not supported. See the [design document](https://github.com/langchain-ai/langchain-azure/blob/main/libs/azure-ai/docs/hosting/response_branching.md) for usage scenarios and implementation gaps. [#1263](https://github.com/langchain-ai/langchain-azure/pull/1263) [#1260](https://github.com/langchain-ai/langchain-azure/pull/1260) [#1288](https://github.com/langchain-ai/langchain-azure/pull/1288)
  - **[NEW]** We added `toolbox_version` to `AzureAIProjectToolbox` to select a specific toolbox version. Omitting it or setting it to `None` keeps the default toolbox endpoint. [#1294](https://github.com/langchain-ai/langchain-azure/pull/1294)
  - **[Breaking]** We made `ResponsesHostServer` reject `store=False` with HTTP 400 before streaming or graph execution when a LangGraph checkpointer is configured. Clients must omit `store` or set `store=True`; foreground requests without a checkpointer still support `store=False`. Parent-response and branch-checkpoint validation also runs before streaming, returning HTTP 400/404 for invalid requests and a redacted HTTP 500 for unexpected backend failures. Clients must handle these HTTP errors before consuming Response or SSE events. [#1290](https://github.com/langchain-ai/langchain-azure/pull/1290)
  - **[Breaking]** We removed `build_runnable_config_sync()` from the experimental `ResponsesHostServer`. Callers must use `await server.build_runnable_config(request, context)`. [#1250](https://github.com/langchain-ai/langchain-azure/pull/1250)
  - **[Breaking]** We removed isolation and TTL mismatch validation from `FoundryCheckpointSaver` and `FoundryConversationChainStore`. Existing stores retain their settings without rejecting mismatches. The chain store's `on_mismatch` argument is now a deprecated compatibility option; `"fail"` no longer rejects mismatches. Applications must provision existing stores with the intended isolation and TTL. [#1235](https://github.com/langchain-ai/langchain-azure/pull/1235)
  - **[Breaking]** We changed Responses execution errors from `internal_error` with exception details to `server_error` with the fixed message `An internal error occurred.`. Clients must update error-code handling and use server logs for details. [#1232](https://github.com/langchain-ai/langchain-azure/pull/1232)
  - We fixed HITL resumes by requiring `langgraph>=1.2.16,<2.0`, preventing completed tasks and their side effects from running again when outstanding interrupts are answered. [#1258](https://github.com/langchain-ai/langchain-azure/pull/1258)
  - We fixed Azure AI Inference streaming to preserve complete tool calls whose deltas omit `index`. [#1221](https://github.com/langchain-ai/langchain-azure/pull/1221) Thanks to [@pcbeingused333](https://github.com/pcbeingused333).
  - We fixed `AzureAIOpenTelemetryTracer` to mark handled tool failures returned as `ToolMessage(status="error")` as failed spans. [#1160](https://github.com/langchain-ai/langchain-azure/pull/1160) Thanks to [@Ko-Ko-Kirk](https://github.com/Ko-Ko-Kirk).
  - We fixed `cosine_similarity_top_k` to return empty results when no candidate qualifies, honor explicit zero limits and thresholds, and preserve eligible zero or negative similarity scores. [#1238](https://github.com/langchain-ai/langchain-azure/pull/1238) Thanks to [@cr-sbarbouche](https://github.com/cr-sbarbouche).
  - We fixed `AzureCosmosDBMongoVCoreSemanticCache` to use a default similarity threshold of `0.5`, rejecting weak matches while preserving explicitly configured thresholds, including `0.0`. [#1241](https://github.com/langchain-ai/langchain-azure/pull/1241) Thanks to [@cr-sbarbouche](https://github.com/cr-sbarbouche).
  - We reduced hosting storage overhead by reusing State Store clients within a handler and cached store bindings across requests. [#1232](https://github.com/langchain-ai/langchain-azure/pull/1232) [#1262](https://github.com/langchain-ai/langchain-azure/pull/1262)
  - We reduced repeated checkpoint and pending-write reads within Responses requests while preserving normal durability writes and latest-checkpoint checks. [#1261](https://github.com/langchain-ai/langchain-azure/pull/1261)
  - We cached response-chain root IDs to avoid repeatedly traversing response history. [#1251](https://github.com/langchain-ai/langchain-azure/pull/1251)

- **1.2.12**:

  - We fixed `FoundryCheckpointSaver` to select the latest checkpoint and order checkpoint history by LangGraph checkpoint ID rather than storage insertion order, including `before` filtering and namespace isolation. [#1070](https://github.com/langchain-ai/langchain-azure/pull/1070) Thanks to [@tanvir-ux](https://github.com/tanvir-ux).
  - We fixed a `TypeError` when selecting similarity or hybrid search with `search_type` in `AzureSearch.asimilarity_search_with_score`. [#1211](https://github.com/langchain-ai/langchain-azure/pull/1211) Thanks to [@revanth-045](https://github.com/revanth-045).
  - We fixed `AzureAISearchRetriever` to report search request errors instead of an unrelated `KeyError` when asynchronous searches fail. [#1210](https://github.com/langchain-ai/langchain-azure/pull/1210) Thanks to [@pcbeingused333](https://github.com/pcbeingused333).
  - We fixed the File Search example in the models notebook by importing `FileSearchTool` before binding it to the model. [#1208](https://github.com/langchain-ai/langchain-azure/pull/1208)

- **1.2.11**:

  - **[NEW, Preview]** We introduced `AzureContentSafetyPolicyMiddleware` to apply a Content Safety guardrail policy to agent and model messages, tool arguments, and tool results, with support for service-provided transforms and annotations. This requires `azure-ai-contentsafety>=1.1.0b1`. [#1141](https://github.com/langchain-ai/langchain-azure/pull/1141)
  - We mapped MCP approval responses to ordered approve/reject decisions for LangChain `HumanInTheLoopMiddleware`. Invalid or conflicting decisions fail the request without resuming pending interrupts. [#1058](https://github.com/langchain-ai/langchain-azure/pull/1058)
  - We preserved image and file attachments in hosted Responses requests and tool outputs. [#1072](https://github.com/langchain-ai/langchain-azure/pull/1072) [#1073](https://github.com/langchain-ai/langchain-azure/pull/1073)
  - We preserved Responses text citations and their streaming annotation events in hosted agent output. [#1074](https://github.com/langchain-ai/langchain-azure/pull/1074)
  - We deferred model SDK imports during hosting startup while preserving the hosting User-Agent stamp, and added `wrapt` to the `hosting` extra so this instrumentation does not require the `opentelemetry` extra. [#1155](https://github.com/langchain-ai/langchain-azure/pull/1155)
  - We scoped `AzureCosmosDBMongoVCoreSemanticCache` lookups and clearing to the requested `llm_string`, preventing cache hits and deletions across model configurations. [#1030](https://github.com/langchain-ai/langchain-azure/pull/1030) Thanks to [@cr-sbarbouche](https://github.com/cr-sbarbouche).
  - We fixed `AzureAIOpenTelemetryTracer` to accept LangGraph interrupt and resume callbacks without callback errors. [#1075](https://github.com/langchain-ai/langchain-azure/pull/1075) Thanks to [@taekop](https://github.com/taekop).
  - We redacted agent finish output and retriever queries in `AzureAIOpenTelemetryTracer` when content recording is disabled. [#1089](https://github.com/langchain-ai/langchain-azure/pull/1089) Thanks to [@taekop](https://github.com/taekop).
  - We fixed agent requests to honor an explicitly selected agent version while preserving dynamic version resolution for `version="latest"`. [#1041](https://github.com/langchain-ai/langchain-azure/pull/1041)
  - We fixed project endpoint resolution to match service names exactly and honor the supplied `api_version`. [#1099](https://github.com/langchain-ai/langchain-azure/pull/1099) Thanks to [@revanth-045](https://github.com/revanth-045).
  - We updated hosted Responses usage typing for SDK compatibility while preserving cache-write token counts. [#1048](https://github.com/langchain-ai/langchain-azure/pull/1048) Thanks to [@jkennedyvz](https://github.com/jkennedyvz).

- **1.2.10**:

  - We raised the minimum supported Python version from 3.10 to 3.11 in accordance with the repository's Python support policy. Users running Python 3.10 must upgrade their runtime to install this release. [#1021](https://github.com/langchain-ai/langchain-azure/pull/1021)

- **1.2.8**:

  - We extended `AzureAIProjectToolbox` to forward the `x-agent-foundry-call-id` header on toolbox calls, ensuring per-call isolation and authorization on the toolbox side for deployed agents (hosted agent container spec 2.0.0). [#785](https://github.com/langchain-ai/langchain-azure/pull/785)
  - We fixed an issue where the LangGraph hosting wrapper for Microsoft Foundry (`langchain_azure_ai.agents.hosting`) did not stream model reasoning summaries. Hosted agents configured with reasoning summaries now emit them through the streaming Responses output. [#771](https://github.com/langchain-ai/langchain-azure/pull/771)

- **1.2.7**:

  - **[NEW]** We extended `AzureAIProjectToolbox` with skills support: new `get_skills`/`aget_skills` methods load toolbox skills as DeepAgents-ready file mappings, and new `get_resources`/`aget_resources` methods fetch toolbox resources (such as skills) as LangChain `Blob` objects with flexible URI-scheme filtering. [#700](https://github.com/langchain-ai/langchain-azure/pull/700)

- **1.2.6**:

  - We added a hosting User-Agent stamp on OpenAI and Anthropic SDK clients used by LangGraph agents hosted in Microsoft Foundry, so outbound model calls from hosted agents are correctly attributed to `langchain-azure-ai/hosting`. [#671](https://github.com/langchain-ai/langchain-azure/pull/671)
  - We updated dependencies including `aiohttp` and the `uv` group to incorporate maintenance and security updates. [#654](https://github.com/langchain-ai/langchain-azure/pull/654) [#657](https://github.com/langchain-ai/langchain-azure/pull/657) [#663](https://github.com/langchain-ai/langchain-azure/pull/663) [#667](https://github.com/langchain-ai/langchain-azure/pull/667)

- **1.2.5**:

  - We added `messages_key` configurability in `AzureAIMemoryMiddleware` to support agent states that use non-default message field names. [#647](https://github.com/langchain-ai/langchain-azure/pull/647)
  - We improved Azure AI Memory and content safety middleware docstrings with clearer examples, and fixed memory retriever output context formatting for better usability. [#647](https://github.com/langchain-ai/langchain-azure/pull/647)

- **1.2.4**:

  - **[NEW]** We introduced support for hosting LangGraph agents in Microsoft Foundry through `ResponsesHostServer` and `InvocationsHostServer`, including checkpoint integration for conversation state. [#595](https://github.com/langchain-ai/langchain-azure/pull/595)
  - **[NEW]** We introduced Azure AI Memory turn-sync middleware and an on-demand memory retrieval tool to improve multi-turn memory workflows. [#637](https://github.com/langchain-ai/langchain-azure/pull/637)
  - We fixed duplicate conversation history handling and improved parallel tool call handling in hosted Responses flows. [#626](https://github.com/langchain-ai/langchain-azure/pull/626)
  - We updated Azure AI Content Understanding tooling to use the SDK `to_llm_input` helper for improved request shaping. [#554](https://github.com/langchain-ai/langchain-azure/pull/554)
  - We introduced `AzureAIProjectToolbox.get_tools_requiring_approval` to help identify tools that require explicit user approval in agent flows. [#537](https://github.com/langchain-ai/langchain-azure/pull/537)
  - We updated key dependencies such as `urllib3`, `idna`, and `starlette` to incorporate maintenance and security updates. [#592](https://github.com/langchain-ai/langchain-azure/pull/592) [#582](https://github.com/langchain-ai/langchain-azure/pull/582) [#616](https://github.com/langchain-ai/langchain-azure/pull/616) [#623](https://github.com/langchain-ai/langchain-azure/pull/623)

- **1.2.3**:

  - **[NEW]** We introduced `AzureAIProjectToolbox` for accessing tools managed in Azure AI Foundry projects, simplifying tool configuration and management. [#525](https://github.com/langchain-ai/langchain-azure/pull/525)
  - **[NEW]** We migrated speech-to-text tool for Azure AI from the community package, enabling speech integration capabilities. [#499](https://github.com/langchain-ai/langchain-azure/pull/499)
  - We updated `AzureAIOpenTelemetryTracer` to emit OpenTelemetry spec-compliant spans for GenAI operations. [#509](https://github.com/langchain-ai/langchain-azure/pull/509)
  - We patched 21 security alerts across dependency packages including `langsmith`, `cryptography`, `langchain-core`, and dev dependencies to improve package security posture. [#496](https://github.com/langchain-ai/langchain-azure/pull/496)

- **1.2.2**:

  - **[NEW]** We introduced `AzureAIContentUnderstandingLoader` document loader for extracting content from documents, images, audio, and video using Azure AI Content Understanding. [#423](https://github.com/langchain-ai/langchain-azure/pull/423)
  - **[NEW]** We introduced `AzureAIContentUnderstandingTool` for using Content Understanding as an agent tool, also available via `AzureAIServicesToolkit`. [#446](https://github.com/langchain-ai/langchain-azure/pull/446)
  - We introduced `context_extractor` support across content safety middleware classes, so you can control how content is extracted from agent state before safety checks run. [#419](https://github.com/langchain-ai/langchain-azure/pull/419)
  - We introduced `context_extractor` support for `AzureGroundednessMiddleware` and added a notebook example for easier adoption. [#410](https://github.com/langchain-ai/langchain-azure/pull/410)
  - We changed the default implementation of `init_chat_model("azure_ai:<your-model>")` to use the OpenAI Responses API path for improved compatibility with modern LangChain chat model initialization. [#409](https://github.com/langchain-ai/langchain-azure/pull/409)
  - We fixed an `AttributeError` in `AzureAIOpenTelemetryTracer.on_chain_start` when chain inputs were not dictionaries. [#317](https://github.com/langchain-ai/langchain-azure/pull/317)
  - We upgraded the `requests` dependency for this package to include upstream security and maintenance updates. [#417](https://github.com/langchain-ai/langchain-azure/pull/417)
  - We patched multiple high-severity dependency vulnerabilities (including `PyJWT`, `orjson`, and `tornado`) to improve package security posture. [#412](https://github.com/langchain-ai/langchain-azure/pull/412)

- **1.2.1**:

    - You can now use `context_extractor` argument in classes `langchain_azure_ai.agents.middleware.` to configre how middleware instract extract content from your state.
    - We changed the default implementation of `init_chat_model("azure_ai:<your-model>")` to use OpenAI Responses API (this is also the default if using `langchain>=1.2.3`).

- **1.2.0**:

    - We now require `langchain>=1.2` so our streaming implementation matches the latest version of `langchain`.
    - We introduced `langchain_azure_ai.agents.middleware.content_safety.*` namespace which unlocks the power of Azure AI Content Safety with LangChain.
    - We introduced `langchain_azure_ai.tools.builtin.*` namespace with server-side tools that can be used for models running in Microsoft Foundry.
    - We fixed an issue with duplicated spans generated in OpenTelemetry tracer. [#398](https://github.com/langchain-ai/langchain-azure/pull/398).
    - We fixed an issue in `init_embeddings(provider="azure_ai")` where an incorrect kwarg was passed.

- **1.1.0**:

    - Creating agents using Foundry Agents V1 has been deprecated in favor of V2. `langchain_azure_ai.agents.AgentServiceFactory` now using V2 implementation. Namespace `langchain_azure_ai.agents.v1.AgentServiceFactory` is marked as deprecated and requires the extra `v1` to be used.
    - Chat and embedding models using Azure AI Inference SDK has been deprecated in favor of OpenAI-compatible APIs. Namespace `langchain_azure_ai.chat_models.inference.AzureAIChatCompletionsModel` and `langchain_azure_ai.embeddings.inference.AzureAIEmbeddingsModel` are marked as deprecated and require the extra `v1` to be used.

- **1.0.62**:

    - We introduced support for asynchhronous agents operation and tracing using our OpenTelemetry tracer for context to propagate correctly. [#290](https://github.com/langchain-ai/langchain-azure/pull/290).
    - We introduced support for Bash operations in `langchain-azure-dynamic-session`. [#238](https://github.com/langchain-ai/langchain-azure/pull/238).
    - We introduced support for Agent Service V2 in Microsoft Foundry. [PR #257](https://github.com/langchain-ai/langchain-azure/pull/257).
    - We added a new tool to generate images based on OpenAI-compatible image generation models. [PR #325](https://github.com/langchain-ai/langchain-azure/pull/325)
    - We fixed an issue when `on_tool_start` ignores `enable_content_recording`. Now it doesn't. [#261](https://github.com/langchain-ai/langchain-azure/pull/261).
    - We fixed a problem when uploaded files were not considered by the `CodeInterpreterTool` for the Agent Service. [#256](https://github.com/langchain-ai/langchain-azure/pull/256).
    - We fixed an issue when using `AzureAIOpenTelemetryTracer` on a Mac. [#234](https://github.com/langchain-ai/langchain-azure/pull/234).

- **1.0.61**:

    - This release reverts the code to the state of v1.0.5 while updating the version number to 1.0.61.

- **1.0.5**:

    - We fixed an issue with the content type of messages in `AzureAIChatCompletionsModel`. See [#245](https://github.com/langchain-ai/langchain-azure/pull/245).
    - We improve metadata generated for `AzureAIOpenTelemetryTracer`. See [#233](https://github.com/langchain-ai/langchain-azure/pull/233).

- **1.0.4**:

    - We fixed an issue with dependencies resolution for `azure-ai-agents` where the incorrect version was picked up. See [#221](https://github.com/langchain-ai/langchain-azure/pull/221).
    - We fixed an issue with `AzureAIOpenTelemetryTracer` where spans context was not correctly propagated when called from another service. See [#217](https://github.com/langchain-ai/langchain-azure/pull/217).
    - We fixed an issue where `AzureAIOpenTelemetryTracer` where context was deallocated incorrectly, preventing tools like `langdev` to correctly emit traces. See [#212](https://github.com/langchain-ai/langchain-azure/issues/212).
    - We introduced improvements in the order in which environment variables `AZURE_AI_*` are read.
    - Internal: We improved `AzureAIOpenTelemetryTracer` test coverage. See [PR #239](https://github.com/langchain-ai/langchain-azure/pull/239).

- **1.0.2**:

    - We updated the `AzureAIOpenTelemetryTracer` to create a parent trace for multi agent scenarios. Previously, you were required to do this manually, which was unnecesary.

- **1.0.0**:

    - We introduce support for LangChain and LangGraph 1.0.

- **0.1.8**:

    - We fixed some issues with `AzureAIOpenTelemetryTracer`, including compliant hierarchy, tool spans under chat, finish reason normalization, conversation id. See [#167](https://github.com/langchain-ai/langchain-azure/pull/167)
    - We fixed an issue with taking image inputs for declarative agents created with Azure AI Foundry Agents service.
    - We enhanced tool descriptions to improve tool call accuracy. 

- **0.1.7**:

  - **[NEW]**: We introduce LangGraph support for declarative agents created in Azure AI Foundry. You can now compose complex graphs in LangGraph and add nodes that take advantage of Azure AI Agent Service. See [`AgentServiceFactory`](https://github.com/langchain-ai/langchain-azure/blob/f5302dc8dee0975a88effd6106abe6476f23cdc9/libs/azure-ai/langchain_azure_ai/agents/agent_service.py#L44)
  - We fix an issue with the interface of `AzureAIEmbeddingsModel` [#158](https://github.com/langchain-ai/langchain-azure/issues/158).
  - We improve the signatures of the tools `AzureAIDocumentIntelligenceTool`, `AzureAIImageAnalysisTool`, and `AzureAITextAnalyticsHealthTool` [PR #160](https://github.com/langchain-ai/langchain-azure/pull/160).

- **0.1.6**:

  - **[Breaking change]:** Using parameter `project_connection_string` to create `AzureAIEmbeddingsModel` and `AzureAIChatCompletionsModel` is not longer supported. Use `project_endpoint` instead.
  - **[Breaking change]:** Class `AzureAIInferenceTracer` has been removed in favor of `AzureAIOpenTelemetryTracer` which has a better support for OpenTelemetry and the new semantic conventions for GenAI.
  - Adding the following tools to the package: `AzureAIDocumentIntelligenceTool`, `AzureAIImageAnalysisTool`, and `AzureAITextAnalyticsHealthTool`. You can also use `AIServicesToolkit` to have access to all the tools in Azure AI Services.

- **0.1.4**:

  - Bug fix [#91](https://github.com/langchain-ai/langchain-azure/pull/91).

- **0.1.3**:

  - **[Breaking change]:** We renamed the parameter `model_name` in `AzureAIEmbeddingsModel` and `AzureAIChatCompletionsModel` to `model`, which is the parameter expected by the method `langchain.chat_models.init_chat_model`.
  - We fixed an issue with JSON mode in chat models [#81](https://github.com/langchain-ai/langchain-azure/issues/81).
  - We fixed the dependencies for NumpPy [#70](https://github.com/langchain-ai/langchain-azure/issues/70).
  - We fixed an issue when tracing Pyndantic objects in the inputs [#65](https://github.com/langchain-ai/langchain-azure/issues/65).
  - We made `connection_string` parameter optional as suggested at [#65](https://github.com/langchain-ai/langchain-azure/issues/65).

- **0.1.2**:

  - Bug fix [#35](https://github.com/langchain-ai/langchain-azure/issues/35).

- **0.1.1**: 

  - Adding `AzureCosmosDBNoSqlVectorSearch` and `AzureCosmosDBNoSqlSemanticCache` for vector search and full text search.
  - Adding `AzureCosmosDBMongoVCoreVectorSearch` and `AzureCosmosDBMongoVCoreSemanticCache` for vector search.
  - You can now create `AzureAIEmbeddingsModel` and `AzureAIChatCompletionsModel` clients directly from your AI project's connection string using the parameter `project_connection_string`. Your default Azure AI Services connection is used to find the model requested. This requires to have `azure-ai-projects` package installed.
  - Support for native LLM structure outputs. Use `with_structured_output(method="json_schema")` to use native structured schema support. Use `with_structured_output(method="json_mode")` to use native JSON outputs capabilities. By default, LangChain uses `method="function_calling"` which uses tool calling capabilities to generate valid structure JSON payloads. This requires to have `azure-ai-inference >= 1.0.0b7`.
  - Bug fix [#18](https://github.com/langchain-ai/langchain-azure/issues/18) and [#31](https://github.com/langchain-ai/langchain-azure/issues/31).

- **0.1.0**:

  - Introduce `AzureAIEmbeddingsModel` for embedding generation and `AzureAIChatCompletionsModel` for chat completions generation using the Azure AI Inference API. This client also supports GitHub Models endpoint.
  - Introduce `AzureAIOpenTelemetryTracer` for tracing with OpenTelemetry and Azure Application Insights.
