# TensorPC core server architecture

Use this reference when changing or reviewing the server implementation. Paths
are relative to the repository root.

## Scope

This document covers the RPC/service stack rooted at `tensorpc/core`: service
loading, execution, gRPC, HTTP/WebSocket adapters, clients, serialization,
lifecycle, and the embedded background server. It does not cover the separate
`tensorpc.core.distributed` Raft/communication layer or unrelated `core`
subpackages.

## System shape

```text
ServiceDef / YAML / CLI
          |
          v
 ServiceUnit + ServiceUnits        service discovery, metadata, lazy singleton
          |
          v
 ServiceCore / ProtobufServiceCore context, invocation, errors, serialization
       /       |       \
      v        v        v
 sync gRPC  async gRPC  HTTP + WebSocket
 server.py  asyncserver  httpservers/*
      ^        ^        ^
      |        |        |
 RemoteManager / AsyncRemoteManager / HTTP and WebSocket clients
```

The protobuf service adapters should be thin. The reusable behavior belongs in
`ServiceCore`/`ProtobufServiceCore`; object discovery belongs in
`serviceunit.py`; wire encoding belongs in `core_io.py`.

## Layer ownership

| Layer | Primary files | Responsibility |
|---|---|---|
| Definition | `defs.py`, `serve*/__main__.py` | `Service`, `ServiceDef`, YAML/config decoding, CLI assembly |
| Discovery | `serviceunit.py`, `marker.py` | Import class, inspect methods, attach metadata, lazy instance creation, lifecycle/event registry |
| Context/execution | `server_core.py`, `prim.py` | Context variables, method-shape checks, invocation, exception envelopes, local calls |
| Serialization | `core_io.py`, generated protobuf modules | Pickle/JSON/messagepack, ndarray/bytes extraction, chunk framing and reconstruction |
| gRPC adapters | `server.py`, `asyncserver.py` | Bind protobuf servicer, ports/TLS, server lifecycle, sync thread pool or asyncio runtime |
| HTTP/WS adapters | `httpservers/core.py`, `aiohttp_impl.py`, `blacksheep_impl.py` | HTTP endpoints, WebSocket RPC/event routing, connection state and event fan-out |
| Clients | `client.py`, `asyncclient.py`, `httpclient.py` | Call-shape APIs, response decoding, readiness, shutdown, subscriptions |
| Embedding | `bgserver.py` | Async gRPC server in a daemon thread with process/fork integration |

## Service identity and discovery

`ServiceUnit` accepts these class identifiers:

```text
pkg.mod::Class
pkg.mod::Class::Alias
!/absolute/or/relative/file.py::Class
!/absolute/or/relative/file.py::Class::Alias
```

For `pkg.mod::Counter::Stats`, the canonical module key is
`pkg.mod::Counter`. Each eligible `value` method is registered as both
`pkg.mod::Counter.value` and `Stats.value`. A definition without an alias has
only the canonical key. Registering the same class twice creates two service
units and therefore two independent instances/configurations, as demonstrated
by `tensorpc/services/serv_def.yaml`.

Discovery details that affect compatibility:

- The service class is imported when `ServiceCore` builds `ServiceUnits`.
- The object is constructed lazily with `Class(**config)` on the first service
  or lifecycle access.
- Properties and class methods are skipped.
- Names beginning with `__` are skipped, but a single-leading-underscore method
  is currently exposed. Do not use `_name` as an RPC privacy boundary.
- Static methods are supported. With a marker and `@staticmethod`, follow the
  established order: marker outermost, `@staticmethod` immediately above the
  function.
- Metadata records parameter kinds and sync/async/generator shape. It does not
  currently enforce type annotations.
- Decorators in `marker.py` set exactly one TensorPC metadata object on a
  function/descriptor; stacking multiple TensorPC service markers is invalid.

`ServiceUnits` maps every service key to its owning unit and assigns numeric
IDs used by WebSocket clients. Numeric IDs are connection/server-instance
details; string service keys are the stable user contract.

## Invocation path

A normal Python gRPC call follows this path:

1. `RemoteManager` or `AsyncRemoteManager` serializes `(args, kwargs)` and a
   string service key into a protobuf request.
2. `RemoteObjectService` or `AsyncRemoteObjectService` selects the matching
   `ProtobufServiceCore` operation.
3. `ProtobufServiceCore` decodes data and chooses unary/generator/stream
   execution.
4. `ServiceCore` enters `ServerContext`, resolves the service and metadata,
   asserts the expected method shape, and invokes the shared instance.
5. A successful result is encoded using the request flags. Service exceptions
   are converted to JSON containing `error` and traceback `detail`; clients
   raise `RemoteException`.

The async adapter propagates a per-RPC done event for unary and chunked-unary
calls. Service code can access it with `prim.get_async_rpc_done_event()`. This
is not yet a uniform cancellation contract across every streaming path.

### Contexts

`server_core.py` uses `contextvars`:

- `ServerGlobalContext`: local URL, sync/async mode, ports, and the async
  server's shared `aiohttp.ClientSession`.
- `ServerContext`: exposed server properties, current service key, JSON-call
  flag, loopback flag, and optional RPC-done event.

`tensorpc/core/prim.py` is the service-facing access layer. Its methods are only
valid inside the corresponding context. Lifecycle handlers are deliberately
run in loopback execution context. Local in-process calls through
`execute_async_service_locally` also set the loopback flag.

## Method-shape dispatch

| Service method | Metadata | Core executor | Client operation |
|---|---|---|---|
| Sync or async function returning one value | `Normal` | `execute_service` or `execute_async_service` | `remote_call` / `remote_json_call` |
| Sync or async generator yielding values | `Normal` + generator metadata | generator executor | `remote_generator` |
| Ordinary unary function repeatedly invoked from one input stream | `Normal` | repeated unary | `stream_remote_call` |
| Function consuming a stream and returning one value | `ClientStream` | client-stream executor | `client_stream` |
| Generator consuming a stream and yielding a stream | `BiStream` | generator executor | `bi_stream` |
| Async zero-argument event producer | `WebSocketEventProvider` | WS event executor | `subscribe` + `on` |

Chunked variants reuse the same service metadata. They change framing, not
service semantics.

## Runtime and concurrency model

### Sync gRPC

`server.py` uses `grpc.server(ThreadPoolExecutor(max_workers=max_threads))`.
Each service unit owns one shared object, so multiple worker threads can call
the same object concurrently. `ServiceCore` intentionally does not acquire its
`_exec_lock`; services must use their own lock or `prim.get_exec_lock()` when
they require global serialization.

The sync execution path rejects async functions and async generators. Lifecycle
dispatch invokes only synchronous handlers.

### Async gRPC

`asyncserver.py` uses `grpc.aio.server`. It accepts sync or async unary methods,
and normal server-generator RPCs dispatch to either sync or async generators.
For client-stream and bidirectional methods, prefer async service methods that
consume the async input iterator; the current sync branches are not a reliable
cross-runtime contract. Synchronous service functions are called directly by
`execute_async_service`; they are not automatically moved to an executor.
Blocking CPU or I/O work therefore blocks the server event loop unless the
service offloads it.

Async tasks can interleave on the same service instance. Use `asyncio.Lock` or
another explicit concurrency policy for shared mutable state.

### Combined HTTP/WebSocket

`asyncserver.serve_with_http` shares one `ProtobufServiceCore` between gRPC and
the aiohttp adapter. HTTP and WebSocket calls therefore reach the same service
instances and state. The sync combined server runs sync gRPC in a background
thread and the HTTP event loop in the calling thread, again sharing instances.

The aiohttp implementation is the active default. A BlackSheep/uvicorn adapter
exists as an alternative but is not selected by the main server modules.

## Lifecycle

Lifecycle functions use `@marker.mark_server_event(event_type=...)`.

Async gRPC order is:

```text
Init -> bind/listen preparation -> BeforeServerStart -> server.start()
     -> AfterServerStart -> serve -> Exit
```

Sync gRPC order is:

```text
Init -> bind/listen preparation -> BeforeServerStart -> server.start()
     -> serve -> Exit
```

Current behavioral differences matter:

- The sync server does not emit `AfterServerStart`.
- Sync lifecycle dispatch silently ignores async handlers.
- Async lifecycle dispatch supports sync and async handlers.
- Async `Exit` skips a service that was never initialized; sync `Exit` can
  initialize such a service before invoking its exit handler.
- Standalone HTTP adapter startup initializes services but does not mirror the
  complete gRPC lifecycle. Combined HTTP mode relies on the gRPC task to drive
  lifecycle events.

Treat each of these as compatibility behavior until an intentional migration
and regression tests define a unified contract.

## Serialization and chunking

`core_io.py` supports JSON, pickle, messagepack, and array-aware variants.
Python gRPC clients default to `PickleArray`; JSON calls default to `JsonArray`.
Array-aware encodings separate NumPy arrays and bytes from the object skeleton,
avoiding conversion to nested JSON lists.

Normal gRPC calls must fit the configured gRPC message limit. `length` is
interpreted as MiB and sets max send/receive options when positive. Chunked
calls split array/byte payloads into `RemoteCallStream` frames (default client
chunk size 256 KiB), reconstruct them with `FromBufferStream`, then invoke the
same service executor.

Serialization flags are echoed on responses. Preserve this symmetry when
changing codecs. Never assume JSON and pickle have identical accepted values;
services can detect JSON calls with `prim.is_json_call()`.

## HTTP and WebSocket surfaces

The aiohttp adapter exposes protobuf-over-HTTP JSON RPC, a simple JSON RPC
endpoint, protobuf-over-HTTP pickle RPC, file upload/download/status endpoints,
WebSocket RPC/events, backup WebSockets for large data, and a language-server
route. Endpoint defaults live in `aiohttp_impl.serve_service_core_task` and are
the source of truth.

WebSocket startup sends the string-key-to-numeric-ID map. Calls and event
subscriptions then use numeric IDs. Event providers run only while subscribed;
after each result the handler schedules the provider again. `DynamicEvent` and
`DynamicEvents` attach dynamic subkeys to event payloads.

The current helper/test URLs use `/api/ws`, while adapter route defaults are
`/api/ws/{client_id}` and `/api/ws_backup/{client_id}`. Treat this as a known
contract inconsistency: inspect the concrete caller/server combination rather
than silently changing one side.

## Startup and embedding

- `python -m tensorpc.serve`: async server; optionally combined HTTP/WS.
- `python -m tensorpc.serve_sync`: sync server.
- `server.serve*` / `asyncserver.serve*`: blocking programmatic APIs around a
  `ServiceDef` or an already-created `ProtobufServiceCore`.
- `BACKGROUND_SERVER.start_async`: daemon-thread async gRPC server. With no
  supplied definition it adds built-ins; with a supplied definition it keeps
  that definition and appends `ProcessObserver`. It coordinates fork shutdown
  and can execute a service locally on its event loop.

The CLIs append `BUILTIN_SERVICES`. Low-level programmatic `serve(ServiceDef)`
does not, so callers control built-ins explicitly.

## Trust boundary

The core stack does not provide authentication or authorization, and the HTTP
adapter enables permissive CORS. Pickle endpoints deserialize Python objects.
Do not expose a default TensorPC server to untrusted clients or networks. TLS
encrypts transport but is not an authorization layer.
