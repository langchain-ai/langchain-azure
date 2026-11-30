"""Factory to create and manage agents in Azure AI Foundry."""

import logging
from typing import (
    Any,
    Callable,
    Dict,
    Literal,
    Optional,
    Sequence,
    Set,
    Type,
    Union,
)

from azure.ai.agents import AgentsClient
from azure.core.credentials import TokenCredential
from azure.identity import DefaultAzureCredential
from langchain.agents import AgentState
from langchain_core.tools import BaseTool
from langchain_core.utils import pre_init
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt.chat_agent_executor import (
    AgentStateWithStructuredResponse,
    Prompt,
    StateSchemaType,
)
from langgraph.prebuilt.tool_node import ToolNode
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer
from pydantic import BaseModel, ConfigDict, PrivateAttr

from langchain_azure_ai._api.base import deprecated
from langchain_azure_ai.agents._v1.prebuilt.declarative import (
    PromptBasedAgentNode,
    _get_tool_definitions,
    _get_tool_resources,
)
from langchain_azure_ai.agents._v1.prebuilt.tools import AgentServiceBaseTool
from langchain_azure_ai.utils.env import get_project_endpoint

logger = logging.getLogger(__package__)


def external_tools_condition(
    state: MessagesState,
) -> Literal["tools", "__end__"]:
    """Determine the next node based on whether the AI message contains tool calls."""
    ai_message = state["messages"][-1]
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return "tools"
    return "__end__"


@deprecated(
    since="1.1.0",
    message="`langchain_azure_ai.agents.v1.*` uses `azure-ai-agents` library which is "
    "deprecated. Use `langchain_azure_ai.agents.AgentServiceFactory` instead, "
    "which uses the new `azure-ai-projects` library.",
    alternative="langchain_azure_ai.agents.AgentServiceFactory",
)
class AgentServiceFactory(BaseModel):
    """Factory to create and manage prompt-based agents in Azure AI Foundry.

    To create a simple echo agent:

    ```python
    from langchain_azure_ai.agents import AgentServiceFactory
    from langchain_core.messages import HumanMessage
    from azure.identity import DefaultAzureCredential

    factory = AgentServiceFactory(
        project_endpoint=(
            "https://resource.services.ai.azure.com/api/projects/demo-project",
        ),
        credential=DefaultAzureCredential()
    )

    agent = factory.create_prompt_agent(
        name="my-echo-agent",
        model="gpt-4.1",
        instructions="You are a helpful AI assistant that always replies back
                        "saying the opposite of what the user says.",
    )

    messages = [HumanMessage(content="I'm a genius and I love programming!")]
    state = agent.invoke({"messages": messages})

    for m in state['messages']:
        m.pretty_print()
    ```

    !!! note
        You can also create `AgentServiceFactory` without passing any parameters
        if you have set the `AZURE_AI_PROJECT_ENDPOINT` environment variable and
        are using `DefaultAzureCredential` for authentication.

    Agents can also be created with tools. For example, to create an agent that
    can perform arithmetic using a calculator tool:

    ```python
    # add, multiply, divide are simple functions defined elsewhere
    # those functions are documented and with proper type hints

    tools = [add, multiply, divide]

    agent = factory.create_prompt_agent(
        name="math-agent",
        model="gpt-4.1",
        instructions="You are a helpful assistant tasked with performing "
                        "arithmetic on a set of inputs.",
        tools=tools,
    )
    ```

    You can also use the built-in tools in the Agent Service. Those tools only
    work with agents created in Azure AI Foundry. For example, to create an agent
    that can use Code Interpreter.

    ```python
    from langchain_azure_ai.agents.prebuilt.tools import AgentServiceBaseTool
    from azure.ai.agents.models import CodeInterpreterTool

    # Upload a file first using the Azure AI Agents SDK
    agents_client = project_client.agents
    file = agents_client.files.upload_and_poll(
        file_path="data.csv", purpose=FilePurpose.AGENTS
    )
    code_interpreter = CodeInterpreterTool(file_ids=[file.id])

    agent = factory.create_prompt_agent(
        name="code-interpreter-agent",
        model="gpt-4.1",
        instructions="You are a helpful assistant that can run complex "
                        "mathematical functions precisely via tools.",
        tools=[AgentServiceBaseTool(tool=code_interpreter)],
    )

    state = agent.invoke({"messages": [HumanMessage(content="Summarize the data.")]})
    ```

    To add files to an ongoing conversation after the agent has been invoked at
    least once, use ``update_thread_resources``:

    ```python
    from azure.ai.agents.models import (
        CodeInterpreterToolResource,
        ToolResources,
    )

    new_file = agents_client.files.upload_and_poll(
        file_path="more_data.csv", purpose=FilePurpose.AGENTS
    )

    factory.update_thread_resources(
        agent,
        ToolResources(
            code_interpreter=CodeInterpreterToolResource(
                file_ids=[new_file.id]
            )
        ),
    )
    ```
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, protected_namespaces=())

    _agent_nodes: Dict[str, PromptBasedAgentNode] = PrivateAttr(default_factory=dict)
    """Internal mapping of agent ID to PromptBasedAgentNode, used to support
    ``update_thread_resources`` on compiled graphs created by this factory."""

    project_endpoint: Optional[str] = None
    """The project endpoint associated with the AI project. If this is specified,
    then the `endpoint` parameter becomes optional and `credential` has to be of type
    `TokenCredential`."""

    credential: Optional[TokenCredential] = None
    """The API key or credential to use to connect to the service. If using a project 
    endpoint, this must be of type `TokenCredential` since only Microsoft EntraID is 
    supported."""

    api_version: Optional[str] = None
    """The API version to use with Azure. If None, the 
    default version is used."""

    client_kwargs: Dict[str, Any] = {}
    """Additional keyword arguments to pass to the client."""

    @pre_init
    def validate_environment(cls, values: Dict) -> Any:
        """Validate that required values are present in the environment."""
        values["project_endpoint"] = get_project_endpoint(values)

        # Copy so that neither the shared default nor the caller's dict changes.
        client_kwargs = dict(values["client_kwargs"])
        if values["api_version"]:
            client_kwargs["api_version"] = values["api_version"]

        client_kwargs["user_agent"] = "langchain-azure-ai"
        values["client_kwargs"] = client_kwargs

        return values

    def _initialize_client(self) -> AgentsClient:
        """Initialize the AgentsClient."""
        credential: TokenCredential
        if self.credential is None:
            credential = DefaultAzureCredential()
        else:
            credential = self.credential

        if self.project_endpoint is None:
            raise ValueError(
                "The `project_endpoint` parameter must be specified to create the "
                "AgentsClient."
            )

        return AgentsClient(
            endpoint=self.project_endpoint,
            credential=credential,
            **self.client_kwargs,
        )

    def delete_agent(
        self, agent: Union[CompiledStateGraph, PromptBasedAgentNode]
    ) -> None:
        """Delete an agent created with create_prompt_agent.

        Args:
            agent: The CompiledStateGraph representing the agent to delete.

        Raises:
            ValueError: If the agent ID cannot be found in the graph metadata.
        """
        if isinstance(agent, PromptBasedAgentNode):
            agent.delete_agent_from_node()
        else:
            if not isinstance(agent, CompiledStateGraph):
                raise ValueError(
                    "The agent must be a CompiledStateGraph instance "
                    "or a DeclarativeChatAgentNode created with this "
                    "factory."
                )

            client = self._initialize_client()

            agent_ids = self.get_agents_id_from_graph(agent)
            if not agent_ids:
                logger.warning("[WARNING] No agent ID found in the graph metadata.")
            else:
                for agent_id in agent_ids:
                    client.delete_agent(agent_id)
                    logger.info("Deleted agent with ID: %s", agent_id)

    def get_agents_id_from_graph(self, graph: CompiledStateGraph) -> Set[str]:
        """Get the Azure AI Foundry agent associated with a state graph."""
        agent_ids = set()
        for node in graph.nodes.values():
            if node.metadata and "agent_id" in node.metadata:
                agent_ids.add(node.metadata.get("agent_id"))
        return agent_ids  # type: ignore[return-value]

    def update_thread_resources(
        self,
        agent: Union[CompiledStateGraph, PromptBasedAgentNode],
        tool_resources: Any,
    ) -> None:
        """Update tool resources on the active conversation thread of an agent.

        Use this method to add or replace file resources (e.g. for
        ``CodeInterpreterTool``) on an already-running conversation thread,
        enabling mid-conversation file uploads.

        Args:
            agent: The CompiledStateGraph (returned by ``create_prompt_agent``)
                or the PromptBasedAgentNode (returned by
                ``create_prompt_agent_node``) whose thread to update.
            tool_resources: The tool resources to set on the thread. For
                example, to expose additional files to the code interpreter::

                    from azure.ai.agents.models import (
                        CodeInterpreterToolResource,
                        ToolResources,
                    )

                    factory.update_thread_resources(
                        agent,
                        ToolResources(
                            code_interpreter=CodeInterpreterToolResource(
                                file_ids=[new_file.id]
                            )
                        )
                    )

        Raises:
            ValueError: If ``agent`` is a ``CompiledStateGraph`` that was not
                created by this factory instance.
            RuntimeError: If no thread has been created yet (i.e. the agent has
                not been invoked at least once).
        """
        if isinstance(agent, PromptBasedAgentNode):
            agent.update_thread_resources(tool_resources)
        elif not isinstance(agent, CompiledStateGraph):
            raise ValueError(
                "The agent must be a CompiledStateGraph instance "
                "or a PromptBasedAgentNode created with this factory."
            )
        else:
            agent_ids = self.get_agents_id_from_graph(agent)
            found = False
            for agent_id in agent_ids:
                if agent_id in self._agent_nodes:
                    self._agent_nodes[agent_id].update_thread_resources(tool_resources)
                    found = True
            if not found:
                raise ValueError(
                    "Could not find the agent node associated with this graph. "
                    "Make sure the graph was created by this factory instance."
                )

    def create_prompt_agent_node(
        self,
        name: str,
        model: str,
        description: Optional[str] = None,
        tools: Optional[
            Union[
                Sequence[Union[AgentServiceBaseTool, BaseTool, Callable]],
                ToolNode,
            ]
        ] = None,
        instructions: Optional[Prompt] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        response_format: Optional[Dict[str, Any]] = None,
        trace: bool = False,
    ) -> PromptBasedAgentNode:
        """Create a prompt-based agent node in Azure AI Foundry.

        This method creates a new agent in Azure AI Foundry and returns a
        :class:`~langchain_azure_ai.agents._v1.prebuilt.declarative.PromptBasedAgentNode`
        that references it.  The node itself does not perform any creation; it
        only holds a reference to the existing agent and handles request/response
        building.

        Args:
            name: The name of the agent.
            model: The model to use for the agent.
            description: An optional description of the agent.
            tools: The tools to use with the agent. This can be a list of BaseTools
                callables, or tool definitions, or a ToolNode.
            instructions: The prompt instructions to use for the agent.
            temperature: The temperature to use for the agent.
            top_p: The top_p to use for the agent.
            response_format: The response format to use for the agent.
            trace: Whether to enable tracing.

        Returns:
            A
            :class:`~langchain_azure_ai.agents._v1.prebuilt.declarative.\
PromptBasedAgentNode`
            wrapping the newly created agent.
        """
        logger.info("Validating parameters...")
        if not isinstance(instructions, str):
            raise ValueError("Only string instructions are supported momentarily.")

        logger.info("Initializing AgentsClient")
        client = self._initialize_client()

        agent_params: Dict[str, Any] = {
            "model": model,
            "name": name,
            "instructions": instructions,
        }

        if description:
            agent_params["description"] = description
        if temperature is not None:
            agent_params["temperature"] = temperature
        if top_p is not None:
            agent_params["top_p"] = top_p
        if response_format is not None:
            agent_params["response_format"] = response_format

        if tools is not None:
            agent_params["tools"] = _get_tool_definitions(tools)
            tool_resources = _get_tool_resources(tools)
            if tool_resources is not None:
                agent_params["tool_resources"] = tool_resources

        agent = client.create_agent(**agent_params)
        logger.info("Created agent with name: %s (%s)", agent.name, agent.id)

        node = PromptBasedAgentNode(
            client=client,
            agent=agent,
            name=name,
            trace=trace,
        )
        if node.agent_id is not None:
            self._agent_nodes[node.agent_id] = node
        return node

    def create_prompt_agent(
        self,
        model: str,
        name: str,
        description: Optional[str] = None,
        tools: Optional[
            Union[
                Sequence[Union[AgentServiceBaseTool, BaseTool, Callable]],
                ToolNode,
            ]
        ] = None,
        instructions: Optional[Prompt] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        response_format: Optional[Dict[str, Any]] = None,
        state_schema: Optional[StateSchemaType] = None,
        context_schema: Optional[Type[Any]] = None,
        checkpointer: Optional[Checkpointer] = None,
        store: Optional[BaseStore] = None,
        interrupt_before: Optional[list[str]] = None,
        interrupt_after: Optional[list[str]] = None,
        trace: bool = False,
        debug: bool = False,
    ) -> CompiledStateGraph:
        """Create a prompt-based agent in Azure AI Foundry.

        Args:
            name: The name of the agent.
            description: An optional description of the agent.
            model: The model to use for the agent.
            tools: The tools to use with the agent. This can be a list of BaseTools,
                callables, or tool definitions, or a ToolNode.
            instructions: The prompt instructions to use for the agent.
            temperature: The temperature to use for the agent.
            top_p: The top_p to use for the agent.
            response_format: The response format to use for the agent.
            state_schema: The schema for the state to pass to the agent.
                If None, AgentStateWithStructuredResponse is used if response_format
                is specified, otherwise AgentState is used.
            context_schema: The schema for the context to pass to the agent.
            checkpointer: The checkpointer to use for the agent.
            store: The store to use for the agent.
            interrupt_before: A list of node names to interrupt before.
            interrupt_after: A list of node names to interrupt after.
            trace: Whether to enable tracing. When enabled, an OpenTelemetry tracer
                will be created using the project endpoint and credential provided
                to the factory. Requires the ``opentelemetry`` extra. When False,
                the factory does not load or attach this tracer.
            debug: Whether to enable debug mode.

        Returns:
            A CompiledStateGraph representing the agent workflow.

        Raises:
            ImportError: If tracing is enabled and its optional dependencies
                are not installed.
        """
        if trace:
            from langchain_azure_ai.callbacks.tracers.inference_tracing import (
                AzureAIOpenTelemetryTracer,
            )

        logger.info("Creating agent with name: %s", name)

        if state_schema is None:
            state_schema = (
                AgentStateWithStructuredResponse
                if response_format is not None
                else AgentState
            )
        input_schema = state_schema

        builder = StateGraph(state_schema, context_schema=context_schema)

        logger.info("Adding PromptBasedAgentNode")
        prompt_node = self.create_prompt_agent_node(
            name=name,
            description=description,
            model=model,
            tools=tools,
            instructions=instructions,
            temperature=temperature,
            top_p=top_p,
            response_format=response_format,
            trace=trace,
        )
        builder.add_node(
            "foundryAgent",
            prompt_node,
            input_schema=input_schema,
            metadata={"agent_id": prompt_node.agent_id},
        )
        logger.info("PromptBasedAgentNode added")

        builder.add_edge(START, "foundryAgent")

        if tools is not None:
            if isinstance(tools, ToolNode):
                logger.info("Adding 1 ToolNode")
                builder.add_node("tools", tools)
            else:
                # Removing AgentServiceBaseTool from the tools passed to ToolNode
                # as these are automatically handled in the DeclarativeChatAgentNode
                filtered_tools = [
                    t for t in tools if not isinstance(t, AgentServiceBaseTool)
                ]
                if len(filtered_tools) > 0:
                    logger.info("Creating ToolNode with tools")
                    builder.add_node("tools", ToolNode(filtered_tools))
                else:
                    logger.info(
                        "All tools are AgentServiceBaseTool, skipping ToolNode creation"
                    )

        if "tools" in builder.nodes.keys():
            logger.info("Adding conditional edges")
            builder.add_conditional_edges(
                "foundryAgent",
                external_tools_condition,
            )
            logger.info("Conditional edges added")

            builder.add_edge("tools", "foundryAgent")
        else:
            logger.info("No tools found, adding edge to END")
            builder.add_edge("foundryAgent", END)

        logger.info("Compiling state graph")
        graph = builder.compile(
            name=name,
            checkpointer=checkpointer,
            store=store,
            interrupt_after=interrupt_after,
            interrupt_before=interrupt_before,
            debug=debug,
        )

        if trace:
            logger.info("Configuring `AzureAIOpenTelemetry` tracer")
            try:
                tracer = AzureAIOpenTelemetryTracer(
                    enable_content_recording=True,
                    project_endpoint=self.project_endpoint,
                    credential=self.credential,
                    name=name,
                )
            except AttributeError as ex:
                raise ImportError(
                    "Failed to create OpenTelemetry tracer from the project endpoint. "
                    "Check the inner exception to see more details or pass the tracer"
                    "object you want to use with `tracer=my_tracker`."
                ) from ex
            graph = graph.with_config({"callbacks": [tracer]})

        logger.info("State graph compiled")
        return graph
