# SPDX-License-Identifier: Apache-2.0
"""Hidden check: replies to an abandoned RPC must never be handed to a later RPC.

Every test drives the real ``MultiprocExecutor.collective_rpc`` (engine side)
against real ``WorkerProc._execute_worker_rpc`` objects (worker side). The
objects are built with ``__new__`` so that no model, GPU or child process is
needed. Requests and replies are passed between the two sides as opaque
objects: the tests never look inside them, so any wire format works.

CPU only. No model weights are downloaded.
"""

import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc

# --------------------------------------------------------------------------
# Small in-memory stand-ins for the queues, plus a two-worker harness.
# --------------------------------------------------------------------------


class _FakeResponseMQ:
    """One worker's response queue (worker writes, engine reads)."""

    def __init__(self) -> None:
        self.items: deque[Any] = deque()
        # When set, the next dequeue raises TimeoutError once, as if the
        # worker had not answered in time; the reply stays queued.
        self.fail_next_timeout = False

    def __len__(self) -> int:
        return len(self.items)

    def readable(self) -> bool:
        return bool(self.items)

    def enqueue(self, item: Any) -> None:
        self.items.append(item)

    def dequeue(self, timeout: float | None = None) -> Any:
        if self.fail_next_timeout:
            self.fail_next_timeout = False
            raise TimeoutError
        if not self.items:
            if timeout is None:
                raise AssertionError(
                    "blocking dequeue on an empty response queue: the engine "
                    "would hang here"
                )
            raise TimeoutError
        return self.items.popleft()


class _Harness:
    """A MultiprocExecutor wired to two WorkerProc objects through fakes.

    ``fail_rank0``: rank 0's worker method raises.
    ``delay_rank1``: rank 1 does not see the request yet; it is kept in
    ``deferred_rank1`` until ``deliver_rank1()`` is called (a slow worker).
    """

    def __init__(self, enable_fault_tolerance: bool = False, response_mqs=None):
        self.fail_rank0 = False
        self.delay_rank1 = False
        self.deferred_rank1: deque[Any] = deque()
        self.mqs = response_mqs or [_FakeResponseMQ(), _FakeResponseMQ()]
        self.workers = [self._make_worker(0), self._make_worker(1)]

        executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
        executor.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                enable_fault_tolerance=enable_fault_tolerance
            )
        )
        executor.is_failed = False
        executor.futures_queue = deque()
        executor.rpc_broadcast_mq = SimpleNamespace(enqueue=self._broadcast)
        executor.response_mqs = self.mqs
        self.executor = executor

    def _make_worker(self, rank: int) -> Any:
        wp: Any = WorkerProc.__new__(WorkerProc)
        wp.rank = rank
        wp.use_async_scheduling = False
        wp.worker_response_mq = self.mqs[rank]

        def rpc_fn(tag: str) -> str:
            if rank == 0 and self.fail_rank0:
                raise RuntimeError(f"rank 0 failed on {tag}")
            return f"ok-{rank}-{tag}"

        wp.worker = SimpleNamespace(rpc_fn=rpc_fn, echo=lambda x: x)
        return wp

    def _broadcast(self, rpc_request: Any) -> None:
        self.workers[0]._execute_worker_rpc(rpc_request)
        if self.delay_rank1:
            self.deferred_rank1.append(rpc_request)
        else:
            self.workers[1]._execute_worker_rpc(rpc_request)

    def deliver_rank1(self) -> None:
        """Let the slow rank 1 process its oldest outstanding request."""
        self.workers[1]._execute_worker_rpc(self.deferred_rank1.popleft())

    def set_fault_tolerance(self, enabled: bool) -> None:
        self.executor.vllm_config.parallel_config.enable_fault_tolerance = enabled

    def call(self, tag: str, **kwargs):
        return self.executor.collective_rpc("rpc_fn", args=(tag,), **kwargs)


# --------------------------------------------------------------------------
# Sanity: normal operation keeps working.
# --------------------------------------------------------------------------


def test_plain_calls_return_one_reply_per_worker_in_rank_order():
    h = _Harness()
    assert h.call("a") == ["ok-0-a", "ok-1-a"]
    assert h.call("b") == ["ok-0-b", "ok-1-b"]
    assert h.call("c", unique_reply_rank=1) == "ok-1-c"
    assert h.call("d") == ["ok-0-d", "ok-1-d"]
    assert len(h.mqs[0]) == 0 and len(h.mqs[1]) == 0


def test_pipelined_non_blocking_calls_each_get_their_own_replies():
    """Several calls may be outstanding at once; none may lose its replies."""
    h = _Harness()
    f1 = h.call("p1", non_block=True)
    f2 = h.call("p2", non_block=True)
    f3 = h.call("p3", non_block=True)
    assert f3.result() == ["ok-0-p3", "ok-1-p3"]
    assert f1.result() == ["ok-0-p1", "ok-1-p1"]
    assert f2.result() == ["ok-0-p2", "ok-1-p2"]
    assert len(h.mqs[0]) == 0 and len(h.mqs[1]) == 0


# --------------------------------------------------------------------------
# The bug: a reply left over from an abandoned call.
# --------------------------------------------------------------------------


def test_reply_left_by_failed_call_is_not_returned_to_next_call():
    """Rank 0 fails, the call raises at once, rank 1's reply stays queued."""
    h = _Harness()
    h.fail_rank0 = True
    with pytest.raises(RuntimeError, match="rank 0 failed on attempt1"):
        h.call("attempt1")

    h.fail_rank0 = False
    assert h.call("attempt2") == ["ok-0-attempt2", "ok-1-attempt2"]
    assert len(h.mqs[0]) == 0 and len(h.mqs[1]) == 0
    assert h.call("attempt3") == ["ok-0-attempt3", "ok-1-attempt3"]


def test_reply_left_by_timed_out_call_is_not_returned_to_next_call():
    """Rank 1 misses the deadline; its reply is already queued afterwards."""
    h = _Harness()
    assert h.call("warmup") == ["ok-0-warmup", "ok-1-warmup"]

    h.mqs[1].fail_next_timeout = True
    with pytest.raises(TimeoutError, match="timed out"):
        h.call("timed_out", timeout=1.0)

    assert h.call("after_timeout") == ["ok-0-after_timeout", "ok-1-after_timeout"]
    assert len(h.mqs[0]) == 0 and len(h.mqs[1]) == 0


def test_late_reply_arriving_after_next_call_was_sent_is_discarded():
    """The slow worker answers the timed-out call only after the engine has
    already sent the next call. Emptying the queues before sending cannot
    help here: the old reply is not there yet."""
    h = _Harness()
    h.delay_rank1 = True
    with pytest.raises(TimeoutError, match="timed out"):
        h.call("slow", timeout=0.05)

    fut = h.call("next", non_block=True)
    assert fut.poll() is False  # rank 1 has answered nothing yet

    h.deliver_rank1()  # late reply to "slow"
    assert fut.poll() is False  # must not be mistaken for the reply to "next"
    assert not fut.done()

    h.deliver_rank1()  # reply to "next"
    assert fut.poll() is True
    assert fut.result() == ["ok-0-next", "ok-1-next"]

    h.delay_rank1 = False
    assert h.call("final") == ["ok-0-final", "ok-1-final"]
    assert len(h.mqs[0]) == 0 and len(h.mqs[1]) == 0


def test_several_abandoned_calls_in_a_row_then_recovery():
    h = _Harness()
    h.fail_rank0 = True
    for i in range(3):
        with pytest.raises(RuntimeError, match=f"rank 0 failed on bad{i}"):
            h.call(f"bad{i}")
    h.fail_rank0 = False
    assert h.call("good") == ["ok-0-good", "ok-1-good"]
    assert h.call("good", unique_reply_rank=1) == "ok-1-good"
    assert len(h.mqs[0]) == 0 and len(h.mqs[1]) == 0


def test_poll_does_not_block_or_complete_on_a_leftover_reply():
    """poll() sees rank 0's fresh reply and only a leftover reply on rank 1.
    It must report "not ready" without blocking and without losing rank 0's
    reply."""
    h = _Harness()
    h.fail_rank0 = True
    with pytest.raises(RuntimeError, match="rank 0 failed on attempt1"):
        h.call("attempt1")

    h.fail_rank0 = False
    h.delay_rank1 = True
    fut = h.call("retry", non_block=True)

    assert fut.poll() is False
    assert not fut.done()
    assert fut.poll() is False

    h.deliver_rank1()
    assert fut.poll() is True
    assert fut.done()
    assert fut.result() == ["ok-0-retry", "ok-1-retry"]
    assert len(h.mqs[0]) == 0 and len(h.mqs[1]) == 0


@pytest.mark.parametrize("enable_fault_tolerance", [False, True])
def test_poll_with_fresh_failure_and_leftover_reply(enable_fault_tolerance: bool):
    """Rank 0 answers the retry with a failure; rank 1 only has a leftover
    reply. Without fault tolerance the failure is reported straight away.
    With fault tolerance the engine waits for rank 1's real reply first."""
    h = _Harness()
    # Leave a leftover reply on rank 1 (fault tolerance off: fail fast).
    h.fail_rank0 = True
    with pytest.raises(RuntimeError, match="rank 0 failed on attempt1"):
        h.call("attempt1")

    h.set_fault_tolerance(enable_fault_tolerance)
    h.delay_rank1 = True
    fut = h.call("retry2", non_block=True)

    if not enable_fault_tolerance:
        assert fut.poll() is True
        assert fut.done()
        with pytest.raises(RuntimeError, match="rank 0 failed on retry2"):
            fut.result()

        # Rank 1 now answers retry2 late; the third attempt must not see it.
        h.deliver_rank1()
        h.fail_rank0 = False
        h.delay_rank1 = False
        fut3 = h.call("attempt3", non_block=True)
        assert fut3.poll() is True
        assert fut3.result() == ["ok-0-attempt3", "ok-1-attempt3"]
        assert len(h.mqs[0]) == 0 and len(h.mqs[1]) == 0
    else:
        assert fut.poll() is False
        assert not fut.done()

        h.deliver_rank1()
        assert fut.poll() is True
        assert fut.done()
        with pytest.raises(RuntimeError, match="One or more workers failed"):
            fut.result()


# --------------------------------------------------------------------------
# The same, over the real shared-memory message queue.
# --------------------------------------------------------------------------


def _real_queue_pair(max_chunk_bytes: int = 1024) -> tuple[MessageQueue, MessageQueue]:
    """A real one-writer/one-reader shared-memory queue, both ends in this
    process."""
    writer = MessageQueue(1, 1, max_chunk_bytes=max_chunk_bytes, max_chunks=4)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    errors: list[Exception] = []

    def _wait_reader() -> None:
        try:
            reader.wait_until_ready()
        except Exception as e:  # pragma: no cover
            errors.append(e)

    t = threading.Thread(target=_wait_reader, daemon=True)
    t.start()
    writer.wait_until_ready()
    t.join(timeout=10.0)
    assert not t.is_alive() and not errors
    return writer, reader


def _poll_until_done(fut, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not fut.poll():
        assert time.monotonic() < deadline, "timed out waiting for the reply"
        time.sleep(0.005)


def test_real_queue_late_reply_after_timeout_is_discarded():
    """One worker, real queue, real clock: the worker answers 0.6 s after a
    0.2 s deadline, while the next call is already outstanding."""
    writer, reader = _real_queue_pair()
    pending: deque[Any] = deque()

    wp: Any = WorkerProc.__new__(WorkerProc)
    wp.rank = 0
    wp.use_async_scheduling = False
    wp.worker_response_mq = writer
    wp.worker = SimpleNamespace(echo=lambda x: x)

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    executor.is_failed = False
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=pending.append)
    executor.response_mqs = [reader]

    def slow_worker() -> None:
        time.sleep(0.6)
        wp._execute_worker_rpc(pending.popleft())  # late reply to "old"
        time.sleep(0.2)
        wp._execute_worker_rpc(pending.popleft())  # reply to "new"

    t = threading.Thread(target=slow_worker, daemon=True)
    t.start()

    with pytest.raises(TimeoutError, match="timed out"):
        executor.collective_rpc("echo", args=("old",), timeout=0.2)

    assert executor.collective_rpc("echo", args=("new",), timeout=10.0) == ["new"]
    t.join(timeout=5.0)

    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=wp._execute_worker_rpc)
    assert executor.collective_rpc("echo", args=("again",), timeout=10.0) == ["again"]
    assert reader.readable() is False


def test_real_queue_poll_with_large_reply_still_in_transit():
    """A reply larger than one shared-memory chunk travels in two parts: a
    marker in shared memory, then the body on a side socket. If poll() runs
    when only the marker has arrived it must return False without blocking,
    and the reply must still be delivered whole by a later poll()."""
    writer, reader = _real_queue_pair(max_chunk_bytes=1024)
    pending: deque[Any] = deque()

    wp: Any = WorkerProc.__new__(WorkerProc)
    wp.rank = 0
    wp.use_async_scheduling = False
    wp.worker_response_mq = writer
    wp.worker = SimpleNamespace(echo=lambda x: x)

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    executor.is_failed = False
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=pending.append)
    executor.response_mqs = [reader]

    payload = b"A" * 4096  # > max_chunk_bytes, so it takes the two-part path
    fut = executor.collective_rpc("echo", args=(payload,), non_block=True)

    # Let the worker answer, but hold back the body on the side socket.
    real_send = writer.local_socket.send_multipart
    held: list[tuple[Any, dict[str, Any]]] = []
    writer.local_socket.send_multipart = lambda *a, **kw: held.append((a, kw))
    try:
        wp._execute_worker_rpc(pending.popleft())
    finally:
        writer.local_socket.send_multipart = real_send
    assert len(held) == 1

    # Only the marker has arrived.
    assert fut.poll() is False
    assert fut.poll() is False
    assert not fut.done()

    # Release the body.
    send_args, send_kwargs = held.pop()
    real_send(*send_args, **send_kwargs)
    _poll_until_done(fut)
    assert fut.result() == [payload]

    # The queue is still in step: a second large reply and a small one.
    payload2 = b"B" * 4096
    fut2 = executor.collective_rpc("echo", args=(payload2,), non_block=True)
    wp._execute_worker_rpc(pending.popleft())
    _poll_until_done(fut2)
    assert fut2.result() == [payload2]

    fut3 = executor.collective_rpc("echo", args=("small",), non_block=True)
    wp._execute_worker_rpc(pending.popleft())
    _poll_until_done(fut3)
    assert fut3.result() == ["small"]
