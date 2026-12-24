# Responses hosting overview

The hosting integration in `langchain-azure-ai` is built on the
[Agent Server SDK](https://github.com/Azure/azure-sdk-for-python/blob/main/sdk/agentserver/azure-ai-agentserver-responses/README.md).
It implements the SDK's handler interface so
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) agents can
run as [hosted agents in Microsoft Foundry](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/hosted-agents).

[`ResponsesHostServer`](../../langchain_azure_ai/agents/hosting/_responses_host.py) maps a compiled graph to the
[Responses protocol](https://learn.microsoft.com/en-us/azure/foundry/how-to/develop/langchain-hosted-agents#responses-protocol).
It converts request items into graph input and resume commands, converts graph
output into response items and events, and connects graph state to conversation
and recovery context. The SDK provides protocol routing and the server lifecycle.
See also [Invocations hosting](invocations.md).

## 1. Interface

### Dependencies

Install `langchain-azure-ai[hosting]`. It includes
[LangChain](https://docs.langchain.com/oss/python/langchain/overview), LangGraph,
and the Agent Server SDK. Dependency ranges are declared in
[the package manifest](../../pyproject.toml).

[Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) is optional
and uses the same LangGraph hosting interface.

### Constructor

Import the host from `langchain_azure_ai.agents.hosting`. Pass `graph` as a
positional or keyword argument; all other constructor parameters are keyword-only.

| Constructor parameter | Type | Default | Purpose |
| --- | --- | --- | --- |
| `graph` | `CompiledStateGraph` | Required | The compiled graph to serve. |
| `app` | `ResponsesAgentServerHost \| None` | `None` | Use an existing app, or create one from the arguments passed to `ResponsesHostServer` when `app=None`. |
| `options` | `ResponsesServerOptions \| None` | `None` | Configure the app created when `app=None`. If omitted, use default [`ResponsesServerOptions`](https://learn.microsoft.com/en-us/python/api/azure-ai-agentserver-responses/azure.ai.agentserver.responses.responsesserveroptions?view=azure-python): `resilient_background=False` and `steerable_conversations=False`. With an existing `app`, these two fields must match the values used to create it; they are not inferred or checked. |
| `store` | `ResponseProviderProtocol \| None` | `None` | Configure response storage when `app=None`; ignored when an existing `app` is supplied. If omitted with `app=None`, uses [`FileResponseStore`](https://learn.microsoft.com/en-us/python/api/azure-ai-agentserver-responses/azure.ai.agentserver.responses.fileresponsestore?view=azure-python) (JSON files) locally, or [`FoundryStorageProvider`](https://learn.microsoft.com/en-us/python/api/azure-ai-agentserver-responses/azure.ai.agentserver.responses.foundrystorageprovider?view=azure-python) (Foundry storage API) when hosted in [Microsoft Foundry](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/hosted-agents). |
| `conversation_chain_store` | `ConversationChainStoreProtocol \| None` | `None` | If not specified, uses [`FoundryConversationChainStore`](../../langchain_azure_ai/agents/hosting/_responses/conversation_chain_store.py), backed by the [durable state store](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/agent-state-store), to retain the [checkpoint](https://docs.langchain.com/oss/python/langgraph/persistence#checkpoints) reference for the next linear turn. |
| `enable_response_branching` | `bool` | `False` | Require `previous_response_id` requests to start from the named response's exact graph checkpoint, and reject parents that can't provide one. |
| `prefix` | `str` | `""` | Add a prefix to the protocol routes when `app=None`; ignored when an existing `app` is supplied. |
| `applicationinsights_connection_string` | `str \| None` | `None` | Configure Application Insights when `app=None`; ignored when an existing `app` is supplied. |
| `graceful_shutdown_timeout` | `int \| None` | `None` | Configure graceful shutdown when `app=None`; ignored when an existing `app` is supplied. |

The host, options, provider, and conversation-chain protocol types are available
from `langchain_azure_ai.agents.hosting`. `CompiledStateGraph` is defined in
`langgraph.graph.state`.

> [!WARNING]
> Response branching (`enable_response_branching=True`), conversation steering
> (`options.steerable_conversations=True`), and long-running crash recovery
> (`options.resilient_background=True`) are experimental. Each emits its own
> `ExperimentalWarning` when enabled. All are disabled by default; ordinary
> host construction does not emit an experimental warning.

> [!NOTE]
> When `app=None`, pass `store`, `prefix`,
> `applicationinsights_connection_string`, and `graceful_shutdown_timeout`
> directly to `ResponsesHostServer`. When supplying an existing `app`, configure
> these settings when creating `ResponsesAgentServerHost`; passing them to
> `ResponsesHostServer` does not change the supplied app.
>
> With an existing `app`, `resilient_background` and `steerable_conversations`
> in the `options` passed to `ResponsesHostServer` must match the values used
> to create `app`. These values are not automatically inferred from `app` or
> checked for consistency. Passing the same options instance to both
> constructors is the simplest way to keep them aligned.
>
> Supply the graph's [checkpointer](https://docs.langchain.com/oss/python/langgraph/checkpointers) when compiling it.
> The constructor's `store` provider and the request's `store` retention flag
> are separate controls.

### Lifecycle and accessors

| Member | Result / behavior |
| --- | --- |
| `run(host: str = "0.0.0.0", port: int \| None = None) -> None` | Start serving synchronously. |
| `async run_async(host: str = "0.0.0.0", port: int \| None = None) -> None` | Start serving in an async application; await this method. |
| `.app: ResponsesAgentServerHost` | Read-only access to the underlying server. |
| `.graph: CompiledStateGraph` | Read-only access to the hosted graph. With a configured saver, this is a copy that wraps the saver for hosting. |

Both start methods delegate to the Agent Server SDK. With `port=None`, the SDK
uses the `PORT` environment variable or port 8088.

> [!TIP]
> The [CLI](../../langchain_azure_ai/agents/hosting/run.py) supports
> `--protocol responses` and `--option NAME=VALUE`. Configure other constructor
> parameters, including `app` and [branching](response_branching.md), through Python.

### Overridable methods

Override these methods to customize request conversion or graph execution.
The signatures below omit `self`; all five methods are asynchronous.

| Method signature | Responsibility in the default handler |
| --- | --- |
| `async build_input(request: CreateResponse, context: ResponseContext, *, skip_call_ids: frozenset[str] \| None = None) -> dict[str, Any]` | Build the graph input dictionary when the turn needs fresh input. The default uses `messages`; `skip_call_ids` excludes consumed HITL replies from that input. |
| `async build_resume_command(request: CreateResponse, context: ResponseContext, pending: Sequence[Interrupt]) -> tuple[Command \| None, frozenset[str]]` | Convert replies to pending interrupts into `(command, consumed_call_ids)`. Return `None` for the command when no matching reply is found. |
| `async detect_rejection(request: CreateResponse, context: ResponseContext, pending: Sequence[Interrupt]) -> str \| None` | Check pending interrupt replies before building a resume command. Return a rejection message to fail the response, or `None` to continue. |
| `async build_runnable_config(request: CreateResponse, context: ResponseContext) -> RunnableConfig` | Select the thread and checkpoint and supply request context. Branching validation can also call this method before execution. |
| `async handle_create(request: CreateResponse, context: ResponseContext, cancellation_signal: asyncio.Event) -> AsyncIterator[Any]` | Replace the graph execution and Responses event conversion. Yield event payloads as an async iterator and honor the cancellation signal and context's shutdown/recovery lifecycle. |

`CreateResponse` and `ResponseContext` come from the
[Agent Server SDK](https://github.com/Azure/azure-sdk-for-python/blob/main/sdk/agentserver/azure-ai-agentserver-responses/README.md) and are
re-exported by `langchain_azure_ai.agents.hosting`. Import `RunnableConfig`
from `langchain_core.runnables`, `Command` and `Interrupt` from `langgraph.types`,
`AsyncIterator` and `Sequence` from `collections.abc`, and `Any` from `typing`.

For config changes, start with
`await super().build_runnable_config(request, context)` and retain its
hosting-owned entries, including `response_context`. Keys beginning with
`__langchain_azure_` are reserved. The constructor validates the graph schema
before any input conversion runs.

## 2. Calling modes and input/output

Request defaults are `store=true`, `stream=false`, and `background=false`.
✓ means supported under the stated conditions; × means unsupported.

Create, retrieve, cancel, delete, input-item listing, and [server-sent events (SSE)](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses) formatting follow
[Agent Server SDK](https://github.com/Azure/azure-sdk-for-python/blob/main/sdk/agentserver/azure-ai-agentserver-responses/README.md#protocol-endpoints).
A create request returns JSON or SSE according to `stream`. Background execution
requires `store=true`; stored background streams support reconnecting with
`starting_after`. Deleting a response leaves graph checkpoints intact.

The default graph schema requires `messages`. Text, instructions, tool items,
and image/file attachments are supported with a compatible model: request image
URLs and file attachments are converted to LangChain-compatible content blocks
for downstream models, and tool attachments are converted back to Responses
parts in the output. Provider capabilities still apply: OpenAI Chat Completions
does not support file URLs or non-text tool message attachments, and file IDs
are scoped to the provider that created them. Image `file_id` references remain
Responses-native because the LangChain OpenAI adapter does not support standard
image IDs. Files with an explicit `detail` remain Responses-native to preserve
the rendering option. File URL and ID references preserve their `filename` in
Responses output and when forwarded to an OpenAI Responses model. For other
model protocols, omit file `detail` and use a supported attachment source.

With `ChatAnthropic`, inline base64 file attachments require `application/pdf`.
Plain-text `input_file` attachments (`text/plain`) are unsupported through the
hosted Responses converter, including in replayed tool results. Send the
contents as `input_text` for these requests.

LangGraph message and update streams produce assistant text, tool calls/results,
and model-provided reasoning summaries, citations, and usage. Custom graph state
and custom stream events have no default mapping. Models and tools are configured on
the graph; request `model` and `tools` do not reconfigure it.

For inline `input_file` attachments, supply a data URL with a MIME type accepted
by your graph's model. The host uses the supplied MIME type when converting the
attachment to a LangChain file content block. When the type is omitted, the host
tries to infer a concrete MIME type from the filename. If it cannot, the graph
receives the original `input_file` block and can decide how to use it.

## 3. Conversation and state

> [!IMPORTANT]
> When a graph has a checkpointer, requests must use `store=true` (the default).
> `store=false` returns HTTP 400 before streaming or graph execution. Without a
> checkpointer, foreground requests can use `store=false`.

A LangGraph checkpointer determines the conversation's state source:

| Graph configuration | History used on later turns | Input sent to the graph |
| --- | --- | --- |
| Without a checkpointer | Responses history resolved by the provider | History plus current input. |
| With a checkpointer | Saved LangGraph state | Current input only. |

When replaying Responses history, the default host keeps an assistant's tool
call group only if every call has a matching result. If one result is missing,
the host omits the whole group and its remaining results from the graph input.
The host also omits orphaned results. The stored Responses records retain these
items. With a checkpointer, LangGraph restores the saved messages, so calls left
unanswered after a failed or cancelled turn can reach the model.

A complete tool call group and its results keep their original order in both
modes. A model API such as Chat Completions can reject that sequence if a user
message appears between the call group and its results.

`conversation.id` identifies a conversation [thread](https://docs.langchain.com/oss/python/langgraph/persistence#threads). For `previous_response_id`,
the host resolves the parent's conversation or root thread. Threads are scoped
to the platform user when that identity is available. An in-memory saver keeps
state within one process; a persistent saver is needed across restarts.

> [!NOTE]
> Local hosts accept arbitrary strings for `conversation` and
> `conversation.id`. When hosted in Microsoft Foundry, clients must create
> conversations through the platform (`openai_client.conversations.create()` or
> `POST {project_endpoint}/agents/{name}/endpoint/protocols/openai/conversations`)
> and pass the returned `conv_...` ID. Do not pass client-generated strings or
> UUIDs, and do not send `conversation` and `previous_response_id` together in
> the same Foundry request. To target a deployed hosted agent, use
> `project.get_openai_client(agent_name="<name>")` or
> `{project_endpoint}/agents/{name}/endpoint/protocols/openai/responses?api-version=v1`.

With `conversation` or steering, ordinary checkpointed continuation uses the
saved conversation-chain checkpoint. With only `previous_response_id`, it uses
the checkpoint saved with the completed parent response. When no such checkpoint
is available, or the parent is paused on an interrupt, LangGraph selects the
latest checkpoint in the thread. Restoring a paused parent's checkpoint again
would let a repeated answer rerun an approved action. Branching rejects those
parents instead.

### Storage choices

The repository provides the following implementations for different state roles:

| Role | Implementation | Package / backend |
| --- | --- | --- |
| Conversation-chain references | `FoundryConversationChainStore` | `langchain-azure-ai`; local files or Foundry State Store. |
| Graph checkpoints | [`FoundryCheckpointSaver`](../../langchain_azure_ai/agents/hosting/_checkpoint/_foundry_checkpoint_saver.py) | `langchain-azure-ai`; local files or Foundry State Store. |
| Graph checkpoints | [`CosmosDBSaver`](../../../azure-cosmosdb/src/langchain_azure_cosmosdb/aio/_langgraph_checkpoint_store.py) | `langchain-azure-cosmosdb`; [Azure Cosmos DB for NoSQL](https://learn.microsoft.com/en-us/azure/cosmos-db/nosql/overview). |

The State Store-backed implementations use local files under
`~/.agentserver/state_stores` during local development. Set
`AGENTSERVER_STATE_ROOT` to choose another state root, and reuse it across
restarts with the same conversation/thread ID. When hosted in Foundry, they
use Foundry State Store with container protocol `2.0.0` and its request context.
Use a database-backed saver when graph checkpoints must be shared across
local processes or machines.

Supply a checkpointer through `compile(checkpointer=...)`; the host does not add
one. Both hosts require the async `CosmosDBSaver` rather than
[`CosmosDBSaverSync`](../../../azure-cosmosdb/src/langchain_azure_cosmosdb/_langgraph_checkpoint_store.py). Cosmos DB implementations require installing
`langchain-azure-cosmosdb` separately.

### Steering

[Steering](https://github.com/Azure/azure-sdk-for-python/blob/main/sdk/agentserver/azure-ai-agentserver-responses/docs/resilient-responses-developer-guide.md) uses `steerable_conversations=True` to queue the next input
and stop the active turn. It enforces a linear chain and rejects a supplied
parent that is no longer the latest response. A superseded response normally
completes with partial output.

### Branching

Branching uses `enable_response_branching=True` with `previous_response_id`.
It restores the named parent's checkpoint. Siblings can run sequentially or
concurrently: children B and C of A see A+B and A+C respectively. Each child
can become a new parent.

> [!NOTE]
> Branching requires `previous_response_id`; omit `conversation` on a branch
> request. Using only `conversation.id` continues the conversation normally,
> even when branching is enabled. Each branch saves its own response and graph
> checkpoint without updating `conversation_chain_store`.

| Combination | Supported | Notes |
| --- | :---: | --- |
| Branching + async, history-preserving checkpointer | ✓ | The parent response and its checkpoint must remain available to the current user. |
| Branching without a checkpointer | × | Rejected at host construction. |
| Branching + `steerable_conversations=True` | × | Currently unsupported. Disable steering to use branching. |
| Branching from a paused graph | × | Includes [human-in-the-loop (HITL)](https://docs.langchain.com/oss/python/langgraph/interrupts) resume through `previous_response_id` in branching mode. Use ordinary continuation for workflows that pause. |
| Branching + external `app` | × | Branching requires a host-created app. |
| Branching + stored background recovery | ✓ | Subject to the recovery requirements below. |

Parent system messages can remain in checkpoint state. Missing or inaccessible
parents return HTTP 404; invalid branch parents or checkpoints return HTTP 400
before streaming. Unexpected storage errors during these checks return HTTP 500.
Errors during graph execution return a response with
`status="failed"`; streaming clients receive a `response.failed` event.

## 4. Interrupts and recovery

### Human-in-the-loop

LangGraph [`interrupt()`](https://docs.langchain.com/oss/python/langgraph/interrupts) pauses a checkpointed graph. The host exposes two
ways to answer the same pause; use either path. The response can be `completed`
while the graph remains paused.

| Resume path | Output item | Reply item |
| --- | --- | --- |
| Rich resume value or command | `function_call` | `function_call_output` |
| Boolean approval | `mcp_approval_request` | `mcp_approval_response` |

For one pause, routing fields from the emitted SSE events look like this:

```json
[
  {"type": "response.output_item.done",
   "item": {"type": "function_call", "call_id": "interrupt-1"}},
  {"type": "response.output_item.done",
   "item": {"type": "mcp_approval_request", "id": "mcpr_example", "server_label": "langgraph"}}
]
```

Continue the same conversation with branching disabled. To provide a resume
value, send a `function_call_output` using the emitted `call_id` (on Foundry,
`<same-conversation-id>` must be a platform-created `conv_...` ID, or omit
`conversation` and pass `previous_response_id` instead):

```json
{
  "conversation": {"id": "<same-conversation-id>"},
  "input": [{"type": "function_call_output", "call_id": "interrupt-1",
             "output": "{\"resume\":\"continue\"}"}]
}
```

For a boolean decision, send an `mcp_approval_response` using the approval
item's `id` as `approval_request_id`:

```json
{
  "conversation": {"id": "<same-conversation-id>"},
  "input": [{"type": "mcp_approval_response",
             "approval_request_id": "mcpr_example", "approve": true}]
}
```

The host converts the answer into a LangGraph resume command. For custom
interrupts, positive approval resumes with the original interrupt value;
negative approval fails the request and leaves it paused. [`HumanInTheLoopMiddleware`](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)
supports allowed per-action approval/rejection decisions. Conflicting or
disallowed decisions fail the request. Independent parallel interrupts can be
answered separately; unmatched input re-emits outstanding pauses.

> [!NOTE]
> If both reply types answer the same interrupt, `function_call_output` takes
> precedence. The `call_id` and `approval_request_id` come from different output
> fields; copy each from the corresponding emitted item.

### Restart recovery

| Scenario | Restart recovery | Conditions / behavior |
| --- | :---: | --- |
| Foreground request | × | The resilience option does not resume a foreground Responses handler. |
| Stored background request; resilience off | × | Background execution alone provides no handler crash recovery. |
| Stored background request; resilience on | ✓ | Requires persistent response/task storage, conversation-chain state, and graph checkpoints. The host requires a checkpointer when enabling resilience. |

The response store retains protocol data, the conversation-chain store retains
the checkpoint for the next linear turn, and the graph saver retains execution
state.

Recovery uses the current response's saved graph progress, including for a
branch child. Without saved progress, it processes the original input again.

> [!WARNING]
> External effects can repeat across a recovery boundary.

See the public
[Agent Server resilience contract](https://github.com/Azure/azure-sdk-for-python/blob/main/sdk/agentserver/azure-ai-agentserver-responses/docs/resilience-contract.md)
for the protocol lifecycle and the
[Responses resiliency design](response_resiliency.md) for how this host
composes Responses and LangGraph recovery boundaries.

Client cancellation fails the handler with code `cancelled`. Shutdown recovery
follows the conditions above.
