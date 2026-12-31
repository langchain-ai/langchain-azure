<!-- reviewed-through: 010d7bb6 (2026-12-23 UTC) -->
# Lessons from merged work

This initial review covers selected PRs merged from October through December
2026. Each lesson states a rule, explains why it matters, and lists public
evidence from at least three independent cases. Dates are UTC merge dates.
Multiple reviews or revisions of one PR count once.

## Hosting

**Verify the next request when a host change affects saved history or replay.**
Exercise the host endpoint through continuation or resume. Check the visible
output and the next model input or the stored checkpoint, as applicable. A
successful first response can leave the wrong state for the next turn.

- On 2026-12-08, retrying from a completed parent response could pick up a
  failed turn's checkpoint. [#1426, 2a751be5](https://github.com/langchain-ai/langchain-azure/pull/1426)
- On 2026-12-11, a continuation or approval resume could repeat tool calls
  and results from an earlier response. [#1473, 3f8f678d](https://github.com/langchain-ai/langchain-azure/pull/1473)
- On 2026-12-22, a host without a checkpointer could drop assistant messages
  returned as tuples or dicts from both the response and the next turn's
  history. [#1496, 9c089bdc](https://github.com/langchain-ai/langchain-azure/pull/1496)
- On 2026-12-23, replaying a named PDF tool result could change the format of
  the document passed to Anthropic on turn two. [#1448, 3d9c50bc](https://github.com/langchain-ai/langchain-azure/pull/1448)
- Seen 4× (2026-12-08, 2026-12-11, 2026-12-22, 2026-12-23).

**Exercise stream failures after the response has started.** When the client
stays connected, assert that the host preserves the output it has already sent,
emits the protocol's terminal failure, and closes the stream. Test the affected
producer or reader path because the HTTP status is already committed.

- On 2026-12-11, setup failures after `response.created` could bypass the
  Responses handler's failure event. [#1469, 83eaf9f4](https://github.com/langchain-ai/langchain-azure/pull/1469)
- On 2026-12-14, a graph iteration or approval output failure after the first
  token could abort a direct Invocations stream. [#1490, 27f939b0](https://github.com/langchain-ai/langchain-azure/pull/1490)
- On 2026-12-15, a task-backed Invocations stream could hang when the worker
  was cancelled after partial output. [#1494, 4280f968](https://github.com/langchain-ai/langchain-azure/pull/1494)
- Seen 3× (2026-12-11, 2026-12-14, 2026-12-15).

## Telemetry

**Inspect exported telemetry with content recording disabled.** Assertions
should cover the affected span attributes, status descriptions, events, or log
bodies. Verify that raw content is omitted and that intended metadata such as
error types and scores is still available. Content can reach several exporter
fields through different callbacks.

- On 2026-12-09, span status descriptions included raw exception text with
  content recording disabled. [#1442, 53106901](https://github.com/langchain-ai/langchain-azure/pull/1442)
- On 2026-12-10, scalar tool results and free-text evaluation explanations
  could still be exported. [#1466, ea133a99](https://github.com/langchain-ai/langchain-azure/pull/1466)
- On 2026-12-15, `gen_ai.retriever.results` could still export retrieved
  document metadata. [#1501, 40ebcef9](https://github.com/langchain-ai/langchain-azure/pull/1501)
- Seen 3× (2026-12-09, 2026-12-10, 2026-12-15).

## Dependencies

**Run the affected behavior at the dependency version boundaries.** When
changing code or tests that rely on upstream behavior, check the declared
minimum and a newer version allowed by the package. A locked environment can
miss an API missing at the minimum or a behavior that changes in a later release.

- On 2026-10-27, LangGraph 1.2.15 could rerun completed work on an interrupt
  resume. The SDK raised its minimum to 1.2.16. [#1258, 9dacd006](https://github.com/langchain-ai/langchain-azure/pull/1258)
- On 2026-12-21, Azure Search 11.4.0 lacked the enum member used to construct
  the default key field. [#1507, 5fe52894](https://github.com/langchain-ai/langchain-azure/pull/1507)
- On 2026-12-22, sequential interrupt tests assumed shared IDs. Versions
  starting with LangGraph 1.2.20 supplied separate IDs and the host already
  forwarded them correctly. [#1511, f4d7b307](https://github.com/langchain-ai/langchain-azure/pull/1511)
- Seen 3× (2026-10-27, 2026-12-21, 2026-12-22).

**Use a fresh Python process to check imports on startup and first use.** Run
the public entry point with the relevant feature disabled or optional extra
absent. Check the modules loaded by that path, then exercise the feature that
needs the deferred import. A warm interpreter can hide eager imports.

- On 2026-10-12, a plain-text hosting graph loaded model SDKs during
  startup. [#1155, cb9db867](https://github.com/langchain-ai/langchain-azure/pull/1155)
- On 2026-11-16, importing the agent factory loaded optional tracing
  dependencies even with tracing disabled. [#1349, bf2cb798](https://github.com/langchain-ai/langchain-azure/pull/1349)
- On 2026-12-16, standalone Invocations startup and first requests loaded the
  Responses SDK. [#1504, 7d8b0030](https://github.com/langchain-ai/langchain-azure/pull/1504)
- Seen 3× (2026-10-12, 2026-11-16, 2026-12-16).

## Samples

**Run the sample's documented setup and entry point.** Use the documented
Python version and dependencies for the affected steps. Verify a successful
import, readiness, or the expected first result, depending on the change. A
successful SDK test or process exit can miss a broken sample path.

- On 2026-10-15, the Document Intelligence sample imported agent state
  from an unsupported path. [#1181, 4b5bb9bc](https://github.com/langchain-ai/langchain-azure/pull/1181)
- On 2026-11-13, pip in the middleware sample's image could not install the
  declared hosting extra. [#1350, 19ad5754](https://github.com/langchain-ai/langchain-azure/pull/1350)
- On 2026-11-18, the graph-export samples exited successfully under the
  default azd command before starting a server. [#1378, dd36a102](https://github.com/langchain-ai/langchain-azure/pull/1378)
- Seen 3× (2026-10-15, 2026-11-13, 2026-11-18).
