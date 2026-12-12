# Hidden check for the task "vllm-sse-keepalive-idle-streams".
#
# Everything is driven through the public surface of the server:
#   * the `vllm serve` argument parser and `validate_parsed_serve_args`,
#   * the FastAPI application returned by `build_app(args, ...)`,
#   * HTTP requests to /v1/chat/completions and /v1/completions, sent to the
#     application in-process over the ASGI interface (no socket, no engine).
# The serving handlers are replaced by small stand-ins whose streaming
# generators are controlled by the test, so no model is needed.
#
# Timing: the smallest interval that can be configured is one second. The tests
# never assert that something happens "within N milliseconds"; they wait for an
# observable event (a keep-alive line, the end of the response) with a generous
# limit and then check order and content.
import asyncio
import json

import pytest

from vllm.entrypoints.launchers.app import build_app
from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.openai.engine.protocol import ErrorInfo, ErrorResponse
from vllm.utils.argparse_utils import FlexibleArgumentParser

KEEP_ALIVE = ": keep-alive"  # one SSE comment event is this line + blank line
WAIT = 25.0  # generous limit for "this must happen eventually"

ENDPOINTS = {
    "chat": (
        "/v1/chat/completions",
        {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    ),
    "completion": (
        "/v1/completions",
        {"model": "m", "prompt": "hi", "stream": True},
    ),
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def serve_parser():
    root = FlexibleArgumentParser()
    sub = root.add_subparsers()
    parser = sub.add_parser("serve")
    make_arg_parser(parser)
    return parser


class StandInHandler:
    """Replaces OpenAIServingChat / OpenAIServingCompletion."""

    def __init__(self, make_result):
        self.make_result = make_result
        self.calls = 0

    async def create_chat_completion(self, request, raw_request):
        self.calls += 1
        return self.make_result()

    async def create_completion(self, request, raw_request):
        self.calls += 1
        return self.make_result()


def make_app(cli, make_result):
    args = serve_parser().parse_args(cli)
    validate_parsed_serve_args(args)
    app = build_app(args, supported_tasks=("generate",))
    handler = StandInHandler(make_result)
    app.state.openai_serving_chat = handler
    app.state.openai_serving_completion = handler
    return app, handler


class Call:
    """One HTTP request sent to the ASGI application in this process."""

    def __init__(self, app, endpoint):
        path, payload = ENDPOINTS[endpoint]
        body = json.dumps(payload).encode()
        self.app = app
        self.scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"testserver"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        self._body = body
        self._body_sent = False
        self.disconnected = asyncio.Event()
        self.status = None
        self.headers = {}
        self.raw = b""
        self.complete = False  # the final (more_body=False) message was sent
        self.task = None

    async def _receive(self):
        if not self._body_sent:
            self._body_sent = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        await self.disconnected.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message):
        if message["type"] == "http.response.start":
            self.status = message["status"]
            self.headers = {k.decode().lower(): v.decode() for k, v in message["headers"]}
        elif message["type"] == "http.response.body":
            if not self.disconnected.is_set():
                self.raw += message.get("body", b"")
            if not message.get("more_body", False):
                self.complete = True

    def start(self):
        self.task = asyncio.create_task(self.app(self.scope, self._receive, self._send))
        return self

    # --- what the client has received so far ---
    @property
    def text(self):
        return self.raw.decode()

    def events(self):
        """Complete SSE events received so far (text between blank lines)."""
        parts = self.text.split("\n\n")
        return parts[:-1]

    def keep_alives(self):
        return sum(1 for e in self.events() if e == KEEP_ALIVE)

    def data(self):
        return [e for e in self.events() if e != KEEP_ALIVE]

    async def until(self, predicate, what):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + WAIT
        while not predicate():
            if self.task.done() and not predicate():
                exc = None if self.task.cancelled() else self.task.exception()
                raise AssertionError(
                    f"response ended before: {what}; received {self.text!r}; error {exc!r}"
                )
            if loop.time() > deadline:
                raise AssertionError(
                    f"not observed after {WAIT:.0f}s: {what}; received {self.text!r}"
                )
            await asyncio.sleep(0.02)

    async def finish(self):
        """Wait for the application to finish the request; return its error."""
        done, _ = await asyncio.wait({self.task}, timeout=WAIT)
        assert done, f"the request did not finish within {WAIT:.0f}s; received {self.text!r}"
        if self.task.cancelled():
            return asyncio.CancelledError()
        return self.task.exception()


async def no_leftover_tasks(before):
    """Every task created since `before` was taken must have ended."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10.0
    while True:
        left = [
            t
            for t in asyncio.all_tasks()
            if t not in before and t is not asyncio.current_task() and not t.done()
        ]
        if not left:
            return
        if loop.time() > deadline:
            raise AssertionError(f"tasks still running after the request ended: {left}")
        await asyncio.sleep(0.02)


class Source:
    """A streaming generator as the serving layer would return it, with gates
    the test opens, and a record of how it ended."""

    def __init__(self, chunks, gates=(), error=None, hang_at_end=False):
        self.chunks = list(chunks)
        self.gates = {i: asyncio.Event() for i in gates}  # gate i: before chunk i
        self.error = error
        self.hang_at_end = hang_at_end
        self.produced = []
        self.started = False
        self.finalized = asyncio.Event()
        self.ended_by = None  # "exhausted" | "error" | "closed" | "cancelled"

    def open(self, i):
        self.gates[i].set()

    async def stream(self):
        self.started = True
        try:
            for i, chunk in enumerate(self.chunks):
                if i in self.gates:
                    await self.gates[i].wait()
                self.produced.append(chunk)
                yield chunk
            if self.hang_at_end:
                await asyncio.Event().wait()
            if self.error is not None:
                self.ended_by = "error"
                raise self.error
            self.ended_by = "exhausted"
        except GeneratorExit:
            self.ended_by = "closed"
            raise
        except asyncio.CancelledError:
            self.ended_by = "cancelled"
            raise
        finally:
            self.finalized.set()


def sse(*names):
    return [f"data: {n}\n\n" for n in names]


def data_events(*names):
    return [f"data: {n}" for n in names]


# --------------------------------------------------------------------------
# 1. command line
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "cli, expected",
    [([], 0), (["--sse-keep-alive-interval", "0"], 0), (["--sse-keep-alive-interval", "15"], 15)],
)
def test_option_default_and_valid_values(cli, expected):
    args = serve_parser().parse_args(cli)
    assert args.sse_keep_alive_interval == expected
    validate_parsed_serve_args(args)


@pytest.mark.parametrize("value", ["-1", "-5"])
def test_option_rejects_negative_values(value):
    # Rejected either while parsing (argparse exits) or by the validation step.
    with pytest.raises((SystemExit, ValueError)):
        args = serve_parser().parse_args(["--sse-keep-alive-interval", value])
        validate_parsed_serve_args(args)


@pytest.mark.parametrize("value", ["nan", "inf", "0.5", "abc"])
def test_option_rejects_non_integers(value):
    with pytest.raises((SystemExit, ValueError)):
        args = serve_parser().parse_args(["--sse-keep-alive-interval", value])
        validate_parsed_serve_args(args)


# --------------------------------------------------------------------------
# 2. behaviour that must stay as it is (these pass on the starting code)
# --------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("cli", [[], ["--sse-keep-alive-interval", "0"]])
async def test_disabled_stream_is_unchanged_even_when_idle(endpoint, cli):
    src = Source(sse("a", "b"), gates=[1])
    app, _ = make_app(cli, src.stream)
    call = Call(app, endpoint).start()
    await call.until(lambda: call.data() == data_events("a"), "first chunk")
    await asyncio.sleep(2.5)  # idle; nothing may be added to the stream
    assert call.text == "data: a\n\n"
    src.open(1)
    assert await call.finish() is None
    assert call.status == 200
    assert call.headers["content-type"].startswith("text/event-stream")
    assert call.text == "data: a\n\ndata: b\n\n"
    assert src.ended_by == "exhausted"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
async def test_non_streaming_error_reply_is_unchanged(endpoint):
    def make_error():
        return ErrorResponse(
            error=ErrorInfo(message="bad input", type="BadRequestError", code=400)
        )

    app, handler = make_app(["--sse-keep-alive-interval", "1"], make_error)
    call = Call(app, endpoint).start()
    assert await call.finish() is None
    assert handler.calls == 1
    assert call.status == 400
    assert call.headers["content-type"].startswith("application/json")
    assert json.loads(call.text)["error"]["message"] == "bad input"
    assert KEEP_ALIVE not in call.text


# --------------------------------------------------------------------------
# 3. keep-alive lines while the stream is idle
# --------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
async def test_keep_alives_repeat_before_first_chunk(endpoint):
    """Queue wait / prompt processing: nothing produced yet."""
    before = asyncio.all_tasks()
    src = Source(sse("first", "[DONE]"), gates=[0])
    app, _ = make_app(["--sse-keep-alive-interval", "1"], src.stream)
    call = Call(app, endpoint).start()
    await call.until(lambda: call.keep_alives() >= 3, "three keep-alive lines")
    assert call.status == 200
    assert call.headers["content-type"].startswith("text/event-stream")
    assert call.data() == []
    # the stream itself was neither stopped nor restarted by the keep-alives
    assert src.started and not src.finalized.is_set()
    src.open(0)
    assert await call.finish() is None
    assert call.complete
    assert call.data() == data_events("first", "[DONE]")
    assert src.ended_by == "exhausted"
    # exact wire format: only whole comment events were added
    assert call.text.replace(KEEP_ALIVE + "\n\n", "") == "data: first\n\ndata: [DONE]\n\n"
    assert call.text.startswith(KEEP_ALIVE + "\n\n")
    await no_leftover_tasks(before)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
async def test_keep_alives_between_chunks_lose_and_reorder_nothing(endpoint):
    before = asyncio.all_tasks()
    names = ["a", "b", "c", "d", "[DONE]"]
    src = Source(sse(*names), gates=[1, 3])
    app, _ = make_app(["--sse-keep-alive-interval", "1"], src.stream)
    call = Call(app, endpoint).start()

    await call.until(lambda: call.data() == data_events("a"), "chunk a")
    n0 = call.keep_alives()
    await call.until(lambda: call.keep_alives() >= n0 + 2, "keep-alives after a")
    assert call.data() == data_events("a")
    src.open(1)

    await call.until(lambda: call.data() == data_events("a", "b", "c"), "chunks b, c")
    n1 = call.keep_alives()
    await call.until(lambda: call.keep_alives() >= n1 + 1, "keep-alive after c")
    src.open(3)

    assert await call.finish() is None
    assert call.complete
    events = call.events()
    assert [e for e in events if e != KEEP_ALIVE] == data_events(*names)
    # position of the keep-alives: after "a" and after "c", where the stream idled
    assert events[events.index("data: a") + 1] == KEEP_ALIVE
    assert events[events.index("data: c") + 1] == KEEP_ALIVE
    assert src.produced == sse(*names)
    assert src.ended_by == "exhausted"
    await no_leftover_tasks(before)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
async def test_no_keep_alive_while_chunks_keep_coming(endpoint):
    """The interval counts idle time, not time since the response started:
    a stream that produces a chunk every 0.25 s for 7.5 s with a 3 s interval
    gets no keep-alive line."""
    names = [str(i) for i in range(30)]

    async def steady():
        for n in names:
            await asyncio.sleep(0.25)
            yield f"data: {n}\n\n"

    app, _ = make_app(["--sse-keep-alive-interval", "3"], steady)
    call = Call(app, endpoint).start()
    assert await call.finish() is None
    assert call.text == "".join(sse(*names))


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
async def test_fast_and_empty_streams_end_at_once(endpoint):
    before = asyncio.all_tasks()
    for names in (["a", "b", "c"], []):
        src = Source(sse(*names))
        app, _ = make_app(["--sse-keep-alive-interval", "3600"], src.stream)
        call = Call(app, endpoint).start()
        # must not wait for the interval to pass before ending
        assert await call.finish() is None
        assert call.complete
        assert call.text == "".join(sse(*names))
        assert src.ended_by == "exhausted"
    await no_leftover_tasks(before)


# --------------------------------------------------------------------------
# 4. errors
# --------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
async def test_stream_error_surfaces_as_without_keep_alive(endpoint):
    """An exception raised by the stream after an idle period must reach the
    server exactly as it does when keep-alive is off."""
    outcomes = {}
    for label, cli in (("off", []), ("on", ["--sse-keep-alive-interval", "1"])):
        before = asyncio.all_tasks()
        src = Source(sse("before"), gates=[0], error=RuntimeError("boom"))
        app, _ = make_app(cli, src.stream)
        call = Call(app, endpoint).start()
        if label == "on":
            await call.until(lambda: call.keep_alives() >= 1, "a keep-alive line")
        else:
            await asyncio.sleep(0.2)
        src.open(0)
        error = await call.finish()
        outcomes[label] = (type(error), str(error), call.data(), call.complete)
        assert src.ended_by == "error"
        await no_leftover_tasks(before)
    assert outcomes["off"][0] is RuntimeError and outcomes["off"][1] == "boom"
    assert outcomes["on"] == outcomes["off"]


# --------------------------------------------------------------------------
# 5. client goes away
# --------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("interval", ["1", "3600"])
@pytest.mark.parametrize("where", ["before_first_chunk", "mid_stream"])
async def test_disconnect_stops_the_stream_and_cleans_up(endpoint, interval, where):
    """When the client disconnects while the stream is waiting, the stream's
    own clean-up must run (this is what aborts the request in the engine), the
    request must end, and nothing may be left running."""
    before = asyncio.all_tasks()
    if where == "before_first_chunk":
        src = Source(sse("never"), gates=[0])
    else:
        src = Source(sse("a", "b"), hang_at_end=True)
    app, _ = make_app(["--sse-keep-alive-interval", interval], src.stream)
    call = Call(app, endpoint).start()
    if where == "mid_stream":
        await call.until(lambda: call.data() == data_events("a", "b"), "chunks a, b")
    if interval == "1":
        n = call.keep_alives()
        await call.until(lambda: call.keep_alives() >= n + 1, "a keep-alive line")
    else:
        await call.until(lambda: call.status == 200, "response start")
    assert src.started and not src.finalized.is_set()

    call.disconnected.set()
    try:
        await asyncio.wait_for(src.finalized.wait(), timeout=20.0)
    except asyncio.TimeoutError:
        raise AssertionError(
            "20 s after the client disconnected the stream had still not been closed"
        ) from None
    assert src.ended_by in ("closed", "cancelled")
    await call.finish()
    await no_leftover_tasks(before)
