---
name: tensorpc-core-servers
description: Develop, use, debug, review, or evolve TensorPC services and the tensorpc.core RPC server stack. Use for service classes, ServiceDef/YAML registration, sync or async gRPC, HTTP/WebSocket access, streaming RPCs, lifecycle hooks, serialization, background servers, or server-internal changes. Do not use for unrelated tensorpc.core subsystems such as PFL or datamodel unless they interact with the RPC server.
---

# TensorPC core servers

Treat the current source and focused distributed tests as authoritative. This
skill records non-obvious behavior and change invariants; if source and a
reference disagree, verify with a focused test and update the reference in the
same change.

## Route the task

- Read [references/usage.md](references/usage.md) before writing or consuming a
  service, selecting a client call, configuring a server, or using lifecycle,
  streaming, HTTP, WebSocket, or background-server features.
- Read [references/architecture.md](references/architecture.md) before changing
  `tensorpc/core/server*.py`, `asyncserver.py`, `serviceunit.py`, clients,
  `core_io.py`, HTTP/WebSocket adapters, or service discovery.
- Read [references/improvement-guide.md](references/improvement-guide.md) for
  reviews, refactors, protocol changes, reliability/security work, or any task
  described as improving the server.

## Working rules

1. Identify the intended surface: service implementation, registration,
   transport adapter, execution core, serialization, or client API. Avoid
   solving a transport problem in a service class.
2. Preserve the service identity contract. A definition
   `pkg.mod::Class::Alias` exposes both `pkg.mod::Class.method` and
   `Alias.method`; constructor config is passed as keyword arguments.
3. Match method shape and client operation. Unary, server generator, client
   stream, bidirectional stream, and WebSocket event provider are distinct
   contracts.
4. Assume each service definition owns one lazily created, shared instance.
   Methods may run concurrently, and the framework does not serialize calls.
5. Keep async handlers non-blocking. The async execution core calls synchronous
   service functions directly on the event-loop thread.
6. Use chunked calls for payloads that can exceed configured gRPC message
   limits. Use JSON calls for language-neutral data and pickle calls only on
   trusted boundaries.
7. Preserve context and lifecycle behavior when refactoring. Service code may
   depend on `tensorpc.core.prim` during RPC and lifecycle execution.
8. Add focused regression tests at the lowest relevant layer, then exercise
   both sync and async server paths when shared code changes.

## Fast source map

- Discovery and service metadata: `tensorpc/core/serviceunit.py`
- Execution contexts and RPC implementations: `tensorpc/core/server_core.py`
- Sync gRPC adapter: `tensorpc/core/server.py`
- Async gRPC adapter and combined HTTP server: `tensorpc/core/asyncserver.py`
- Serialization/chunking: `tensorpc/core/core_io.py`
- Sync/async gRPC clients: `tensorpc/core/client.py`,
  `tensorpc/core/asyncclient.py`
- HTTP/WebSocket adapters: `tensorpc/core/httpservers/`,
  `tensorpc/core/httpclient.py`
- Embedded async server thread: `tensorpc/core/bgserver.py`
- Public decorators and service-side context: `tensorpc/core/marker.py`,
  `tensorpc/core/prim.py`
- Executable examples and integration tests: `tensorpc/services/for_test.py`,
  `tensorpc/services/serv_def.yaml`, `test/distributed/test_server*.py`, and
  `test/distributed/test_http_ws.py`

## Completion checks

- Service key, constructor config, decorator, and selected client call agree.
- Sync/async compatibility and blocking behavior are explicit.
- Large data, cancellation, exception, lifecycle, and shutdown behavior are
  covered in proportion to the change.
- Cross-transport changes include serialization and compatibility checks.
- Changes to server behavior update the affected reference in this skill.
