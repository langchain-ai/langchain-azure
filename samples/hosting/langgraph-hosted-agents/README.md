# LangGraph Hosted Agent Samples

This directory contains samples that demonstrate how to host
[LangGraph](https://langchain-ai.github.io/langgraph/) agents on
Microsoft Foundry using the
[`langchain_azure_ai.agents.hosting`](../../../libs/azure-ai/langchain_azure_ai/agents/hosting)
package. The hosting layer adapts any compiled LangGraph runnable into a
REST endpoint that speaks either the **Responses** protocol or the
**Invocations** protocol (or both, on the same port).

All samples use the Responses API for model calls, with
`use_responses_api=True` and `output_version="responses/v1"`. The model API is
independent of the host protocol: both Responses and Invocations hosts use
the Responses API to call models.

Model calls set `store=False` because LangGraph supplies the message history,
including tool calls and results. With a checkpointer, LangGraph restores state
between turns; without one, the Responses host loads prior turns into the graph.
This setting only disables model-side response storage. Hosted Responses storage
stays enabled for conversation history, `previous_response_id`, and checkpoint
recovery.

Each sample has its own code, dependencies, and README for local runs.

For instructions on writing or updating samples, see [AGENTS.md](AGENTS.md).

## Setup paths

Choose its `azd` setup path before running or deploying:

| Sample configuration | Setup path |
| --- | --- |
| `agent.manifest.yaml` and `agent.yaml` | Follow [Using azd](#using-azd) below. |
| `azure.yaml` in [Responses Run](responses/09_run/README.md#run-with-azd) or [Invocations Run](invocations/03_run/README.md#run-with-azd) | Use the sample's explicit hosting-module startup command and azd setup. |
| `azure.yaml` in [Responses Resilient](responses/10_resilient/README.md#deploying-the-agent-to-foundry) or [Invocations Resilient](invocations/04_resilient/README.md#deploying-the-agent-to-foundry) | Initialize the independent azd project using that sample's deployment steps. |
| `azure.yaml` in [Deep Agents](responses/12_deep_agents/SETUP.md) | Complete its resource setup and deployment steps. |
| `azure.yaml` in [Foundry Toolbox](responses/04_foundry_toolbox/README.md#deploying-the-agent-to-foundry) | Initialize with an existing project, model, Toolbox, and registry connection using that sample's deployment steps. |
| Both formats in [Branching](responses/13_branching/README.md#run-with-azd) | Follow the sample's existing-project setup. |

## Start here

**New to hosting? Start with [Responses Basic](responses/01_basic/README.md).**
It is the smallest end-to-end example. Use the
[LangGraph hosting guide](https://learn.microsoft.com/azure/foundry/how-to/develop/langchain-hosted-agents)
for the concepts and protocol comparison.

| Your goal | Start with |
| --- | --- |
| Host an existing compiled graph without changing its implementation | [Responses run entrypoint](responses/09_run/README.md) or [Invocations run entrypoint](invocations/03_run/README.md); point `langgraph.json` at your exported graph |
| Build a custom multi-node workflow | [Responses Workflows](responses/05_workflows/README.md) |
| Persist graph state in Foundry State Store | [Responses Workflows](responses/05_workflows/README.md) uses `FoundryCheckpointSaver` when hosted and an in-memory saver locally; see [durable graph state](../../../libs/azure-ai/README.md#durable-graph-state) |
| Use the Invocations protocol with session continuity | [Invocations Basic](invocations/01_basic/README.md) |
| Add local, remote MCP, or managed Toolbox tools and skills | [Tools](responses/02_tools/README.md), [MCP](responses/03_mcp/README.md), or [Foundry Toolbox](responses/04_foundry_toolbox/README.md) |
| Add tracing or human approval | [Observability](responses/07_observability/README.md) or [HITL](responses/08_hitl/README.md) |
| Recover background work after a restart | [Responses Resilient](responses/10_resilient/README.md) or [Invocations Resilient](invocations/04_resilient/README.md) |
| Branch, rewind, or regenerate from a completed response | [Responses Branching](responses/13_branching/README.md) |

After choosing a sample, follow [local setup](#running-the-agent-host-locally),
use its README for requests, then follow [deployment](#deploying-the-agent-to-foundry).

## Samples

### Responses protocol

| # | Sample | Description |
|---|--------|-------------|
| 1 | [Basic](responses/01_basic/) | Minimal `create_agent` graph hosted as the Responses API. |
| 2 | [Tools](responses/02_tools/) | `@tool` registration. Intermediate tool calls and results are surfaced as `function_call` / `function_call_output` output items. |
| 3 | [MCP](responses/03_mcp/) | Tools loaded at startup from a remote MCP server (GitHub by default) via `langchain_mcp_adapters.client.MultiServerMCPClient`. |
| 4 | [Foundry Toolbox](responses/04_foundry_toolbox/) | Tools and skills loaded from the same Microsoft Foundry Toolbox via `AzureAIProjectToolbox` — call remote tools directly or read an attached skill on demand. |
| 5 | [Workflows](responses/05_workflows/) | Hand-built multi-node `StateGraph` (plan -> tools -> synthesize) hosted as the Responses API. |
| 6 | [Files](responses/06_files/) | Image and file request attachments passed directly to a Responses-compatible model. |
| 7 | [Observability](responses/07_observability/) | Standalone observability sample — minimal `create_agent` graph with GenAI OpenTelemetry tracing wired to the Foundry project's managed Application Insights, with `AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED=true` enabled by default. |
| 8 | [HITL](responses/08_hitl/) | Approval-style human-in-the-loop using `langgraph.types.interrupt`. Pending interrupts surface as the standard OpenAI `mcp_approval_request` output item; the client approves (or rejects) via `mcp_approval_response` — the same flow OpenAI uses for MCP server tool approvals. A paired `function_call` item is also emitted for callers that need to override the proposed payload via `function_call_output`. |
| 9 | [Run entrypoint](responses/09_run/) | The basic `create_agent` graph loaded from `langgraph.json` and hosted through `langchain_azure_ai.agents.hosting.run`. |
| 10 | [Resilient](responses/10_resilient/) | Resilient background Responses with replayable SSE, crash recovery, durable checkpoints, HITL approval, cancellation, and optional active-turn steering. Includes a Textual recovery client. |
| 11 | [LangChain middleware](responses/11_middleware/) | Native `HumanInTheLoopMiddleware` approve/edit/reject plus the official `@before_model` message-limit function. |
| 12 | [Deep Agents](responses/12_deep_agents/) | Official Deep Research workflow with planning, research subagents, Foundry web search, checkpoint-backed virtual files, and Azure Blob Storage integration for downloadable reports. |
| 13 | [Branching](responses/13_branching/) | Remember a number to demonstrate branching, rewind, and regeneration with `previous_response_id`. |

> This tree follows the Agent Framework's [`foundry-hosted-agents`](https://github.com/microsoft/agent-framework/tree/main/python/samples/04-hosting/foundry-hosted-agents)
> folder structure and naming style. Observability coverage for the
> existing samples is documented in the [Tracing](#tracing) section
> below.

### Invocations protocol

| # | Sample | Description |
|---|--------|-------------|
| 1 | [Basic](invocations/01_basic/) | Minimal `create_agent` + `MemorySaver` checkpointer for multi-turn continuity via `agent_session_id` headers/URL params. |
| 2 | [Tools](invocations/02_tools/) | Repo-specific LangChain tools sample. The tool round-trip runs server-side and the client sees only the final assistant text (or token deltas when streaming). This differs from the Agent Framework's current `02_break_glass` sample. |
| 3 | [Run entrypoint](invocations/03_run/) | The basic `create_agent` + `MemorySaver` graph loaded from `langgraph.json` and hosted through `langchain_azure_ai.agents.hosting.run`. |
| 4 | [Resilient](invocations/04_resilient/) | Resilient foreground and background Invocations with stable invocation IDs, crash recovery, durable checkpoints, HITL approval, retrieval, cancellation, and optional steering. Includes a Textual recovery client. |

## Running the Agent Host Locally

You can run any sample through the Azure Developer CLI (`azd ai agent run`)
or directly with Python. Both use a local Python process. Most samples
start with `python main.py`; the run-entrypoint samples use the hosting
module commands [below](#run-the-agent-host-1).

### Using `azd`

The initialization steps below apply to samples with `agent.manifest.yaml`.
For `azure.yaml` projects, use the [setup paths](#setup-paths)
above after installing the prerequisites.

#### Prerequisites

1. **Azure Developer CLI (`azd`)**
   - [Install azd](https://learn.microsoft.com/azure/developer/azure-developer-cli/install-azd)
     and the AI agent extension: `azd ext install azure.ai.agents`
   - Authenticate: `azd auth login`
2. **Azure subscription** with permission to create Foundry projects
   and model deployments (or an existing project you can re-use).
3. **Docker** for container-image builds when deploying Dockerfile samples.

#### Create a new project

No cloning required. Make a new folder and point `azd` at the manifest
on GitHub for the sample you want:

```bash
mkdir my-langchain-agent && cd my-langchain-agent

# Initialize from the manifest (replace the URL with any sample's agent.manifest.yaml)
azd ai agent init -m https://github.com/langchain-ai/langchain-azure/blob/main/samples/hosting/langgraph-hosted-agents/responses/01_basic/agent.manifest.yaml
```

Follow the prompts from `azd ai agent init` to complete initialization.
If you don't have an existing Foundry project and a model deployment,
`azd ai agent init` will guide you through creating them.

#### Provision Azure resources

> Only needed if you don't have an existing Foundry project and model
> deployment.

```bash
azd provision
```

This creates a new resource group containing a Foundry account, a
Foundry project, the requested model deployment, an Application
Insights instance, and a container registry for the agent image.

#### Run the agent host

```bash
azd ai agent run
```

The host serves on `http://127.0.0.1:8088`.

#### Invoke the agent

In another terminal:

```bash
azd ai agent invoke --local "Hello!"
```

Or send a raw HTTP request — every sample's README contains specific
`curl` examples for the protocol(s) it exposes:

```bash
curl -X POST http://127.0.0.1:8088/responses \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello!"}'
```

PowerShell equivalent:

```powershell
(Invoke-WebRequest -Uri http://127.0.0.1:8088/responses `
  -Method POST -ContentType 'application/json' `
  -Body '{"input": "Hello!"}').Content
```

### Using `python`

#### Prerequisites

1. An existing Foundry project
2. A deployed model in your Foundry project
3. Azure CLI installed and authenticated (`az login`)
4. Python 3.11 through 3.14

#### Environment setup

From the sample folder you want to run (e.g. `responses/01_basic/`):

```bash
cd responses/01_basic

# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\Activate.ps1         # Windows (PowerShell)

# 2. Install per-sample dependencies
pip install -r requirements.txt

# 3. Copy and fill in env vars
cp .env.example .env
# edit FOUNDRY_PROJECT_ENDPOINT (and TOOLBOX_NAME for responses/04_foundry_toolbox)
```

Alternatively, install the shared dev dependencies once at this
directory's root using the editable install in
[`requirements.txt`](requirements.txt) and reuse the same virtualenv
across all samples.

#### Run the agent host

Most samples start with:

```bash
python main.py
```

The configuration-driven samples instead start with:

```bash
# responses/09_run
python -m langchain_azure_ai.agents.hosting.run --protocol responses

# invocations/03_run
python -m langchain_azure_ai.agents.hosting.run --protocol invocations
```

The host serves on `http://127.0.0.1:8088`.

#### Invoke the agent

In another terminal, use the `curl` examples in the sample folder's
`README.md`. The minimal one:

```bash
curl -X POST http://127.0.0.1:8088/responses \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello!"}'
```

## Deploying the Agent to Foundry

Once you've tested locally, deploy to Microsoft Foundry.
The steps below use `agent.manifest.yaml`. For `azure.yaml` projects,
follow the sample-specific [setup paths](#setup-paths).

### With an existing Foundry project

If you already have a Foundry project and the necessary Azure resources
provisioned, you can skip the provisioning step. After running
`azd ai agent init -m <agent.manifest.yaml>` and answering the prompts,
you will have an azd project ready for deployment.

### Setting up a new Foundry project

Follow the steps in [Using `azd`](#using-azd) above to set up the
project and provision the necessary Azure resources.

### Deploy

Once the project is set up and resources are provisioned:

```bash
azd deploy
```

This packages the agent into a container image (using each sample's
[`Dockerfile`](responses/01_basic/Dockerfile)), pushes it to the
provisioned container registry, and rolls it out to the Foundry
hosted-agent runtime.

> The Foundry hosting infrastructure injects the following environment
> variables into your agent at runtime:
>
> - `FOUNDRY_PROJECT_ENDPOINT` — the endpoint URL for the Foundry
>   project where the agent is deployed.
> - `AZURE_AI_MODEL_DEPLOYMENT_NAME` — the name of the model deployment
>   provisioned during `azd ai agent init`.
> - `APPLICATIONINSIGHTS_CONNECTION_STRING` — the connection string for
>   the project's Application Insights instance.
> - `TOOLBOX_NAME` — for the [Foundry Toolbox sample](responses/04_foundry_toolbox/),
>   set this in the azd environment as described in its deployment steps.
>
> Each sample's `main.py` reads these names directly, so no code
> changes are required between local-dev and deployed.

### Invoke the Deployed Agent

After deployment, invoke the agent through its dedicated agent endpoint
(`{project_endpoint}/agents/{name}/endpoint/protocols/...`) rather than the
shared project-level `{project_endpoint}/openai/v1/responses` route or a
management URL such as `{project_endpoint}/agents/{name}/versions/<n>` (both
return HTTP `400` or `404`).

For Python Responses clients, use `azure-ai-projects>=2.3.0` to get an
agent-scoped OpenAI client:

```python
import os

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential

project = AIProjectClient(
    endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
    credential=DefaultAzureCredential(),
)
openai_client = project.get_openai_client(agent_name="<agent-name>")

conversation = openai_client.conversations.create()
response = openai_client.responses.create(
    input="Hello!",
    extra_body={"conversation": conversation.id},
)
print(response.output_text)
```

`get_openai_client(agent_name="<agent-name>")` configures the OpenAI SDK with
`base_url="{project_endpoint}/agents/{name}/endpoint/protocols/openai"` and
default query `api-version=v1`. Use the same `base_url` and query parameter if
you instantiate the `OpenAI` client directly.

For direct REST calls, use the agent's protocol endpoints (note the plural
`protocols` segment and `api-version=v1`):

| Protocol | Operation | REST endpoint |
| --- | --- | --- |
| Responses | Create response | `POST {project_endpoint}/agents/{name}/endpoint/protocols/openai/responses?api-version=v1` |
| Responses | Create conversation (platform-managed) | `POST {project_endpoint}/agents/{name}/endpoint/protocols/openai/conversations?api-version=v1` |
| Invocations | Invoke agent | `POST {project_endpoint}/agents/{name}/endpoint/protocols/invocations?api-version=v1` |

> **Local vs. Foundry `conversation` IDs:** Local hosts
> (`http://127.0.0.1:8088/responses`) accept arbitrary strings for
> `conversation` or `conversation.id`. Deployed Foundry endpoints require
> platform-created IDs (`conv_...`) from `conversations.create()` (or
> `POST .../endpoint/protocols/openai/conversations`). Do not pass raw UUIDs or
> custom strings as `conversation`, and do not send `conversation` and
> `previous_response_id` in the same request—either triggers HTTP `400` or
> `404`. Alternatively, omit `conversation` and chain turns with
> `previous_response_id` (plus `agent_session_id` when later turns need the
> same sandbox filesystem).

For the full deployment guide, see the [official deployment
docs](https://learn.microsoft.com/azure/foundry/agents/how-to/deploy-hosted-agent).
Once deployed, learn more about how to manage deployed agents in the
[official management guide](https://learn.microsoft.com/azure/foundry/agents/how-to/manage-hosted-agent).

## Tracing

Each sample emits OpenTelemetry GenAI semantic-convention spans for every
LangGraph node, model call, and tool call via
[`AzureAIOpenTelemetryTracer`](../../../libs/azure-ai/langchain_azure_ai/callbacks/tracers/inference_tracing.py).
The destination is picked **purely from environment variables** — no code
edits needed. First matching rule wins:

| # | Env var(s) set | Where spans go |
|---|----------------|----------------|
| 0 | `OTEL_SDK_DISABLED=true` | nowhere — OTel SDK no-ops |
| 1 | `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (or `OTEL_EXPORTER_OTLP_ENDPOINT`) | OTLP/HTTP collector at that URL |
| 2 | `APPLICATION_INSIGHTS_CONNECTION_STRING` | Azure Monitor directly |
| 3 | `FOUNDRY_PROJECT_ENDPOINT` (always set for the samples) | Foundry project's managed App Insights (connection string auto-resolved over the Foundry control plane; needs `az login` + Reader on the project) |
| 4 | none of the above | tracer attached but no exporter |

Set `AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED=true` to also record
message content, tool arguments, and tool results on the spans (default:
redacted).

The selection logic in every sample's `main()`:

```python
if os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.environ.get(
    "OTEL_EXPORTER_OTLP_ENDPOINT"
):
    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    enable_auto_tracing()
else:
    # auto_configure_azure_monitor resolves App Insights from
    # APPLICATION_INSIGHTS_CONNECTION_STRING first, then falls back to
    # FOUNDRY_PROJECT_ENDPOINT (project-managed App Insights).
    enable_auto_tracing(auto_configure_azure_monitor=True)
```

### Quick recipes

**Foundry project's managed App Insights** (default for the samples,
because `FOUNDRY_PROJECT_ENDPOINT` is required for the chat model
anyway):

```bash
az login
# FOUNDRY_PROJECT_ENDPOINT already set in .env — nothing else to do.
python main.py
```

**Direct App Insights connection string** (bypasses the Foundry resolver
— faster startup, no Reader RBAC needed):

```bash
export APPLICATION_INSIGHTS_CONNECTION_STRING="InstrumentationKey=...;IngestionEndpoint=..."
python main.py
```

**Local OTel Collector**:

```bash
docker run --rm -p 4318:4318 otel/opentelemetry-collector:latest
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4318/v1/traces
python main.py
```

**Off**:

```bash
export OTEL_SDK_DISABLED=true
python main.py
```

Inside the **Foundry hosted-agent sandbox**, `azure-ai-agentserver-core`
has already configured the `TracerProvider` + Azure Monitor exporter for
its per-request server span; the langchain GenAI spans then nest under
that existing span. `enable_auto_tracing(auto_configure_azure_monitor=True)`
detects the existing provider and skips reconfiguring it, so the same
branch still works.
