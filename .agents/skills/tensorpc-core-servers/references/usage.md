# Writing and using TensorPC services

Use this reference for service authoring, registration, startup, and clients.

## Minimal service

Create an importable module, for example `myapp/services.py`:

```python
import asyncio

from tensorpc import marker, prim
from tensorpc.core.serviceunit import ServiceEventType


class Counter:
    def __init__(self, start: int = 0):
        self.value = start
        self._lock = asyncio.Lock()

    async def add(self, delta: int = 1) -> int:
        async with self._lock:
            self.value += delta
            return self.value

    def values(self, count: int):
        for _ in range(count):
            yield self.value

    @marker.mark_server_event(event_type=ServiceEventType.BeforeServerStart)
    def report_address(self) -> None:
        print(f"Counter listening on gRPC port {prim.get_server_grpc_port()}")
```

Every eligible instance/static method becomes remotely callable. Properties,
class methods, and names beginning with `__` are excluded. A method named
`_internal` is currently still exposed; keep helpers outside the service class
or enforce access inside the method if they must not be callable.

One `Counter` object is shared by all calls to that service definition. Protect
mutable state explicitly. In the async server, do not use `time.sleep`, blocking
file/network I/O, or long CPU work on the event loop.

## Register the service

### YAML

```yaml
services:
  - module_name: myapp.services::Counter::Stats
    config:
      start: 10
```

`config` is passed as `Counter(**config)`. It must be `{}` when empty. This
definition exposes:

```text
myapp.services::Counter.add
myapp.services::Counter.values
Stats.add
Stats.values
```

Prefer a short alias for application calls and retain the canonical key for
diagnostics. Aliases must not collide with other registered service keys.

### Python

```python
from tensorpc.core.defs import Service, ServiceDef

service_def = ServiceDef([
    Service("myapp.services::Counter::Stats", {"start": 10}),
])
```

The command-line launchers append TensorPC built-in services. Low-level
programmatic `serve(service_def)` calls do not.

## Start a server

Use the async server for new services unless the entire service set is strictly
synchronous:

```bash
python -m tensorpc.serve \
  --port=50051 \
  --serv_def_file=path/to/services.yaml
```

Enable the shared HTTP/WebSocket adapter:

```bash
python -m tensorpc.serve \
  --port=50051 \
  --http_port=50052 \
  --serv_def_file=path/to/services.yaml
```

For a strictly synchronous service set:

```bash
python -m tensorpc.serve_sync \
  --port=50051 \
  --serv_def_file=path/to/services.yaml
```

Modules can also be supplied directly as positional Fire arguments, using the
same `module::Class::Alias` syntax. YAML is preferable for repeatable config.

Useful options:

- `length`: normal gRPC max send/receive size in MiB; `-1` leaves the library
  default.
- `max_threads`: sync gRPC worker count. It does not serialize a service object.
- `wait_time`: inactivity timeout works in the sync implementation; do not rely
  on it in the current async implementation.
- `ssl_key_path` and `ssl_crt_path`: server TLS inputs. Test both gRPC and HTTP
  surfaces when using combined mode.
- `port=-1`: request an available port in programmatic/background flows.

Wait for readiness before the first call instead of sleeping a fixed duration.

## Choose the method and client operation together

| Desired behavior | Service declaration | Sync client | Async client |
|---|---|---|---|
| One request, one result | ordinary `def`/`async def` | `remote_call` | `await remote_call` |
| Language-neutral unary | ordinary function returning JSON-compatible/array data | `remote_json_call` | `await remote_json_call` |
| One request, many results | generator/async generator, no stream marker | iterate `remote_generator` | `async for ... in remote_generator` |
| Many independent unary inputs on one RPC | ordinary unary function | iterate `stream_remote_call` | `async for ... in stream_remote_call` |
| Client sends stream, server returns one value | `@marker.mark_client_stream` | `client_stream` | `await client_stream` |
| Client and server both stream | `@marker.mark_bidirectional_stream` generator | iterate `bi_stream` | `async for ... in bi_stream` |
| Large unary/generator/stream payloads | same service declaration | `chunked_*` variant | `chunked_*` variant |
| Push event over WebSocket | async zero-arg `@marker.mark_websocket_event` | WebSocket client | WebSocket client |

Calling a marked stream method with `remote_call`, or calling a normal method
with `client_stream`/`bi_stream`, fails the server's metadata assertion and is
returned as `RemoteException`.

## gRPC clients

Synchronous:

```python
from tensorpc import RemoteManager

with RemoteManager("localhost:50051") as client:
    client.wait_for_remote_ready(timeout=10)
    print(client.remote_call("Stats.add", 2))
    print(list(client.remote_generator("Stats.values", 3)))
```

Asynchronous:

```python
import asyncio

from tensorpc import AsyncRemoteManager


async def main() -> None:
    async with AsyncRemoteManager("localhost:50051") as client:
        await client.wait_for_remote_ready(timeout=10)
        value = await client.remote_call("Stats.add", 2)
        print(value)
        async for item in client.remote_generator("Stats.values", 3):
            print(item)


asyncio.run(main())
```

Context-manager exit closes the channel; it does not shut down the remote
server. Call `shutdown()` only when this client owns the server lifetime.

Inspect runtime metadata when debugging key or shape mismatches:

```python
meta = client.query_server_meta()
method_meta = client.query_service_meta("Stats.add")
```

The async versions of these methods must be awaited.

## Streaming service patterns

### Server generator

```python
class Files:
    def chunks(self, path: str, chunk_size: int = 256 * 1024):
        with open(path, "rb") as stream:
            while chunk := stream.read(chunk_size):
                yield chunk
```

Call with `remote_generator` or `chunked_remote_generator`, not `remote_call`.

### Client stream

```python
class Uploads:
    @marker.mark_client_stream
    async def total_bytes(self, stream_iter, label: str) -> tuple[str, int]:
        total = 0
        async for chunk in stream_iter:
            total += len(chunk)
        return label, total
```

The first service parameter is the server-provided stream iterator; remaining
positional/keyword arguments come from the initial request. For a sync server,
use a synchronous method and ordinary `for` loop.

### Bidirectional stream

```python
class Transform:
    @marker.mark_bidirectional_stream
    async def scale(self, stream_iter, factor: float):
        async for item in stream_iter:
            yield item * factor
```

For static methods, keep the marker outermost:

```python
@marker.mark_bidirectional_stream
@staticmethod
async def scale(stream_iter, factor):
    ...
```

Use chunked variants when any input or output item can be large. Client-side
`rpc_chunk_size` defaults to 256 KiB and can be tuned independently from the
normal gRPC message limit.

## Lifecycle hooks

```python
class ResourceService:
    @marker.mark_server_event(event_type=ServiceEventType.Init)
    async def initialize(self) -> None:
        ...

    @marker.mark_server_event(event_type=ServiceEventType.BeforeServerStart)
    def before_listen(self) -> None:
        port = prim.get_server_grpc_port()

    @marker.mark_server_event(event_type=ServiceEventType.AfterServerStart)
    async def after_listen(self) -> None:
        ...

    @marker.mark_server_event(event_type=ServiceEventType.Exit)
    async def close(self) -> None:
        ...
```

Use the async server for async lifecycle handlers. The sync server skips async
handlers and does not emit `AfterServerStart`. Make cleanup idempotent because
shutdown may be initiated by RPC, keyboard interruption, embedding teardown,
or a fork hook.

Lifecycle methods are metadata handlers, not normal RPC endpoints in intent;
they still appear in the current method registry, so do not put secrets in
their callable arguments or rely on naming for access control.

## Service-side primitives

Inside an RPC or lifecycle handler, `tensorpc.core.prim` provides:

- current service key and JSON/loopback flags;
- gRPC/HTTP ports and sync/async mode;
- service lookup for in-process composition;
- shutdown events and optional async RPC-done event;
- the shared execution lock;
- the async server's shared HTTP client session.

Do not call these from module import time or unrelated background threads
without propagating the context. Prefer passing explicit values into detached
tasks.

## HTTP and WebSocket clients

For HTTP protobuf-over-JSON RPC:

```python
import aiohttp

from tensorpc import get_http_url
from tensorpc.core.httpclient import http_remote_call

url = get_http_url("localhost", 50052)
async with aiohttp.ClientSession() as session:
    result = await http_remote_call(session, url, "Stats.add", 2)
```

This surface is unary. Python gRPC remains the complete API for all streaming
shapes.

WebSocket clients use `WebsocketClient` for unary JSON RPC and subscriptions.
The adapter's current default route includes a client ID:

```python
client_id = "my-unique-client"
async with session.ws_connect(
    f"http://localhost:50052/api/ws/{client_id}"
) as ws:
    client = WebsocketClient(ws)
    await client.subscribe("Clock.tick")
    await client.on("Clock.tick", on_tick)
    value = await client.remote_json_call("Stats.add", 1)
```

`get_websocket_url()` and an older integration test omit the client-ID segment;
verify the deployed adapter route before depending on the helper.

An event provider must be async, non-generator, and accept no RPC parameters:

```python
class Clock:
    @marker.mark_websocket_event
    async def tick(self):
        await asyncio.sleep(1)
        return time.time()
```

It is repeatedly scheduled while at least one client subscribes. The rate is
therefore controlled by the function itself; include an await/delay for periodic
events. Use `mark_websocket_dynamic_event` with `DynamicEvent`/`DynamicEvents`
when one provider emits named subevents.

## Background server

`tensorpc.core.bgserver.BACKGROUND_SERVER` embeds an async gRPC server in a
daemon thread:

```python
from tensorpc.core.bgserver import BACKGROUND_SERVER

port = BACKGROUND_SERVER.start_async(service_def, port=-1)
try:
    result = BACKGROUND_SERVER.execute_service("Stats.add", 1)
finally:
    BACKGROUND_SERVER.stop()
```

`execute_service` is an in-process loopback call scheduled on the server event
loop. The global background server is single-instance. It stops before a fork;
do not cache its port across fork boundaries.

## Error and trust guidance

- Service exceptions arrive as `RemoteException` containing the remote
  traceback detail. Assert on behavior, not local exception type identity.
- JSON calls should return JSON-safe structures, NumPy arrays, or bytes handled
  by the array-aware codec. Use `prim.is_json_call()` when the representation
  must differ for non-Python clients.
- Pickle calls can carry arbitrary Python objects but must be limited to trusted
  clients. The core server has no built-in auth/authorization.
- Prefer TLS plus a separate authenticated/private network boundary for remote
  deployments; TLS alone does not authorize service keys.

## Focused verification

Use the existing examples as executable specifications:

```bash
pytest -q test/distributed/test_server.py
pytest -q test/distributed/test_server_async.py
pytest -q test/distributed/test_http_ws.py
```

Add a regression to the relevant file when introducing a method shape or
transport behavior. For pure discovery/core changes, add a smaller unit test
when possible so failures do not require a subprocess server.
