# Improving the TensorPC core server

Use this reference to plan, implement, or review server changes. It separates
current behavior from desired hardening so an agent does not accidentally turn
an observation into an incompatible refactor.

## Start with an impact map

| Change area | Inspect first | Minimum compatibility coverage |
|---|---|---|
| Service loading, aliases, decorators, method metadata | `serviceunit.py`, `marker.py` | canonical + alias keys, config construction, static/instance methods, every method shape |
| Execution/context/errors | `server_core.py`, `prim.py` | sync + async unary, generator, JSON flag, loopback/context cleanup, remote exception |
| gRPC lifecycle or ports/TLS | `server.py`, `asyncserver.py` | startup readiness, all lifecycle events, shutdown RPC, keyboard/teardown path, secure and insecure binding |
| Serialization/chunking | `core_io.py`, client/server chunk methods | empty/scalar/nested data, ndarray/bytes, codec flags, multi-chunk request and response, malformed/incomplete stream |
| HTTP endpoint | `httpservers/*_impl.py`, `httpclient.py` | status/error mapping, JSON and pickle parity, payload limit, shutdown integration |
| WebSocket RPC/events | `httpservers/core.py`, `httpclient.WebsocketClient` | route handshake, service-ID map, unary RPC, subscribe/unsubscribe, event error, large/chunked event, disconnect cleanup |
| Client API | `client.py`, `asyncclient.py` | sync/async parity, timeout, cancellation, close vs shutdown, relay where applicable |
| Embedded/background runtime | `bgserver.py` | dynamic port, readiness, loopback execution, stop, atexit/fork, restart |
| Protobuf schema | `tensorpc/protos`, generated exports, both clients/servers | old/new peer compatibility or explicit version negotiation, all affected transports |

## Invariants to preserve or intentionally migrate

1. **Stable string keys.** Canonical and alias keys must resolve to the same
   method on one service instance. Numeric WebSocket IDs may change per server.
2. **One definition, one shared instance.** Lazy construction and constructor
   config must stay deterministic. If scope changes (per-call/per-connection),
   make it explicit and migration-safe.
3. **Shape agreement.** Method metadata, server dispatch, and client operation
   must agree before user code runs.
4. **Codec symmetry.** A request's encoding flags govern its response; arrays,
   bytes, skeletons, and chunk boundaries must round-trip.
5. **Context cleanup.** `ServerContext`/`ServerGlobalContext` must be set during
   service work and reset after success, exception, and cancellation.
6. **Exception termination.** A stream emits one remote error and terminates;
   unary errors become `RemoteException` client-side.
7. **Lifecycle at-most-once per phase.** Startup and exit handlers must have a
   documented ordering relative to listening/readiness and be safe across every
   shutdown path.
8. **Shared-state concurrency is explicit.** A performance change must not
   silently move user code between a thread pool and event loop or add global
   serialization.
9. **Shutdown drains ownership correctly.** Stop accepting work, resolve/cancel
   owned tasks, run cleanup once, close transports/sessions, and release
   distributed/process resources.
10. **Trust behavior is visible.** Pickle, dynamic loading, permissive CORS, and
    service exposure must not become reachable from a broader boundary without
    an explicit security design.

## Verified current gaps and asymmetries

These are improvement candidates, not permission to change behavior without
tests and migration consideration.

### Lifecycle and shutdown

- Sync gRPC does not emit `AfterServerStart`; async gRPC does.
- Sync lifecycle dispatch ignores async handlers. Sync `Exit` may initialize an
  otherwise-unused service, while async `Exit` skips it.
- Standalone HTTP startup runs `Init` but does not mirror the full gRPC
  lifecycle contract.
- Sync combined gRPC+HTTP starts the HTTP adapter in standalone mode, so `Init`
  and async-member/shutdown ownership can differ from the async combined path.
  Cover this mode explicitly before changing shared lifecycle code.
- The async server computes a `wait_interval` from `wait_time` but waits only on
  `async_shutdown_event`; inactivity timeout behavior is not implemented there.
- Async graceful-shutdown coroutine state is kept in the module-global
  `_cleanup_coroutines` list. Multiple server instances/event loops deserve
  explicit ownership tests.
- Background-server readiness uses both `ProcessObserver` and a thread event;
  changes must define whether "ready" means port chosen, socket listening, or
  lifecycle complete.

Recommended direction: define one lifecycle state machine, make readiness mean
the socket is accepting calls and `AfterServerStart` has completed, and make
shutdown idempotent. Introduce compatibility tests before unifying behavior.

### Async execution and cancellation

- Sync service methods execute inline on the async event loop and can block all
  transports sharing that loop.
- RPC-done cancellation context is wired for only part of the RPC surface.
- Execution wrappers catch `BaseException`, which can convert cancellation or
  process-level exceptions into ordinary remote failures.
- WebSocket work is turned into tasks before queue insertion; the queue bounds
  queued handles, not necessarily total created work.

Recommended direction: define an execution policy in metadata/config (inline,
executor, serialized, or custom), propagate cancellation uniformly, catch
service exceptions without swallowing runtime control signals, and enforce
backpressure before task creation.

### Transport/config consistency

- The URL helper and older WebSocket test use `/api/ws`, while adapter defaults
  require `/api/ws/{client_id}`.
- TLS guards in current async/HTTP code check `ssl_key_path` twice instead of
  independently validating key and certificate paths.
- Supplying `grpc_options` replaces computed message-size/reuse-port options
  instead of merging them.
- Sync and async servers have different credential APIs and option surfaces.
- HTTP handlers usually encode remote failures in a protobuf/JSON body while
  returning HTTP 200; simple JSON behavior differs between aiohttp and
  BlackSheep paths.

Recommended direction: create a typed shared server configuration, validate it
once, derive all transport settings from it, and publish a single endpoint/error
contract. Preserve old call signatures with adapters during migration.

### Security boundary

- Eligible service methods are exposed by reflection; single-underscore names
  are not private.
- The core has no authentication, authorization, service allowlist, rate limit,
  or request-size policy shared across transports.
- Pickle RPC deserializes Python objects, dynamic file/module loading is
  supported, HTTP CORS is permissive, and remote traceback details are returned
  to clients.

Recommended direction: first document trusted deployment assumptions. Then add
opt-in authentication/authorization and explicit exposure metadata, make JSON
the default for untrusted boundaries, disable pickle/dynamic loading there, and
separate public errors from server logs. Do not claim TLS solves authorization.

### Observability and protocol evolution

- Service metadata is introspectable, but there is no protocol capability
  negotiation/version handshake for codecs, chunking, route variants, or
  cancellation behavior.
- Request identity, structured latency/error metrics, queue depth, and lifecycle
  state are not consistently surfaced across transports.
- Many paths print tracebacks directly rather than using structured loggers.

Recommended direction: add correlation IDs and structured metrics at
`ProtobufServiceCore`, then transport-specific fields in adapters. Add a
capability/version block to `QueryServerMeta` before incompatible protocol
changes.

### Testing seams

- Existing integration tests are valuable but subprocess-heavy and do not
  cover every lifecycle/cancellation/security branch.
- HTTP/WebSocket tests contain the route inconsistency noted above.
- Sync/async/HTTP behavior is partly duplicated, making drift easy.

Recommended direction: add table-driven unit tests around `ServiceUnit` and
`ServiceCore` with small fake services, codec property/round-trip tests, and a
shared transport conformance suite. Keep a small number of end-to-end process
tests for real socket and shutdown behavior.

## Safe change sequence

1. State the current behavior with a focused regression test, especially when
   fixing an asymmetry.
2. Define the desired contract at the shared-core level and list compatibility
   impact for sync gRPC, async gRPC, HTTP, WebSocket, and background embedding.
3. Change the lowest owning layer. Avoid copying logic into multiple adapters.
4. Add failure-path tests: service exception, cancellation/disconnect, malformed
   data, partial chunk stream, startup failure, and repeated shutdown as
   relevant.
5. Run the narrow unit tests, then both sync and async distributed tests. Run
   HTTP/WebSocket tests for any shared serialization or lifecycle change.
6. Update `architecture.md` or `usage.md` in this skill when observable behavior
   changes.

## Review questions

- Does this change affect service keys, lazy construction, or shared instance
  state?
- Can user code now run on a different thread/event loop or concurrently where
  it did not before?
- Are sync and async servers intentionally the same or intentionally different?
- Do normal, chunked, JSON, pickle, HTTP, and WebSocket paths still encode the
  same logical result/error?
- What happens when the caller disappears halfway through work or a chunked
  stream?
- Is lifecycle ordering unambiguous relative to port binding and readiness?
- Does shutdown work before startup completes, during active RPCs, and twice?
- Has the reachable trust boundary expanded?
- Is a protocol/version handshake needed for old peers?
- Did the change update this skill so the next agent does not rediscover it?

## Focused test ladder

```bash
# Existing transport integrations
pytest -q test/distributed/test_server.py
pytest -q test/distributed/test_server_async.py
pytest -q test/distributed/test_http_ws.py

# Broader distributed surface when shared core/protocol code changes
pytest -q test/distributed
```

Run secure, distributed-mode, or large-payload tests only when the change
touches those paths; add them if a previously untested invariant is being made
part of the contract.
