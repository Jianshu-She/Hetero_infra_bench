"""Test rig: a real engine core loop between a scripted client and a scripted worker.

What is real
  - ``EngineCoreProc``: its own ``__init__`` runs, and ``run_busy_loop()`` runs
    in a thread of its own (the "engine thread").
  - ``MultiprocExecutor``: ``execute_model`` / ``sample_tokens`` /
    ``collective_rpc`` and the futures they return.
  - The worker's response queue: a shared-memory ``MessageQueue`` (writer end
    held by the "worker", reader end by the executor).
  - The worker's reply path: ``WorkerProc._execute_worker_rpc`` ->
    ``enqueue_output``.

What is a stand-in
  - ``EngineCore.__init__`` (it would load a model): replaced by a function
    that sets the attributes the loop uses, with a recording scheduler.
  - The handshake and the two socket threads of ``EngineCoreProc.__init__``.
    The test plays the client: it puts inputs on ``engine.input_queue`` exactly
    as the input socket thread does (aborts also go on ``engine.aborts_queue``).
  - The broadcast queue from the executor to the workers: every request is kept
    until the test releases it, then handed unopened to the worker code. So the
    test decides when a step's model output "arrives".

No model, no GPU, no child process, no network.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any
from unittest import mock

from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc

ADD = EngineCoreRequestType.ADD
ABORT = EngineCoreRequestType.ABORT
UTILITY = EngineCoreRequestType.UTILITY
START_DP_WAVE = EngineCoreRequestType.START_DP_WAVE
WAKEUP = EngineCoreRequestType.WAKEUP

# How long the test waits for something that a correct engine does at once.
PATIENCE_S = 5.0


class EventLog:
    """Ordered record of what the engine did. Appended to from both threads."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.entries: list[tuple[str, Any, float]] = []

    def add(self, kind: str, value: Any = None) -> int:
        with self._cond:
            self.entries.append((kind, value, time.monotonic()))
            self._cond.notify_all()
            return len(self.entries) - 1

    def find(self, kind: str, match=lambda value: True, start: int = 0) -> int | None:
        """Index of the first entry of this kind at or after `start`."""
        with self._cond:
            for i in range(start, len(self.entries)):
                k, v, _ = self.entries[i]
                if k == kind and match(v):
                    return i
        return None

    def wait_for(
        self, kind: str, match=lambda value: True, timeout: float = PATIENCE_S,
        start: int = 0,
    ) -> int | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for i in range(start, len(self.entries)):
                    k, v, _ = self.entries[i]
                    if k == kind and match(v):
                        return i
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)

    def count(self, kind: str) -> int:
        with self._cond:
            return sum(1 for k, _, _ in self.entries if k == kind)

    def time_of(self, index: int) -> float:
        return self.entries[index][2]

    def kinds(self) -> list[tuple[str, Any]]:
        with self._cond:
            return [(k, v) for k, v, _ in self.entries]


def has(request_id: str):
    return lambda ids: request_id in ids


class RecordingScheduler:
    """Stands in for the scheduler. Every step schedules all live requests."""

    connector = None
    ec_connector = None

    def __init__(self, log: EventLog) -> None:
        self.log = log
        self.requests: dict[str, Any] = {}
        self.steps = 0
        # Called in the engine thread right after an event is recorded.
        self.on_add = lambda request_id: None
        self.on_abort = lambda request_ids: None

    # -- used by the engine loop ------------------------------------------
    def has_requests(self) -> bool:
        return bool(self.requests)

    def has_request(self, request_id: str) -> bool:
        return request_id in self.requests

    def get_num_unfinished_requests(self) -> int:
        return len(self.requests)

    def get_request_counts(self) -> tuple[int, int]:
        return len(self.requests), 0

    def schedule(self, throttle_prefills: bool = False):
        self.steps += 1
        ids = tuple(self.requests)
        self.log.add("schedule", (self.steps, ids))
        return SimpleNamespace(
            step=self.steps,
            request_ids=ids,
            total_num_scheduled_tokens=len(ids),
            pending_structured_output_tokens=False,
        )

    def get_grammar_bitmask(self, scheduler_output):
        self.log.add("grammar", scheduler_output.step)
        return None

    def update_from_output(self, scheduler_output, model_output):
        self.log.add("output", (scheduler_output.step, model_output))
        return {0: SimpleNamespace(step=scheduler_output.step, value=model_output)}

    def add_request(self, request) -> None:
        self.requests[request.request_id] = request
        self.log.add("add", request.request_id)
        self.on_add(request.request_id)

    def finish_requests(self, request_ids, finished_status):
        if request_ids is None:
            self.requests.clear()
            self.log.add("abort_all")
            return []
        if isinstance(request_ids, str):
            request_ids = [request_ids]
        ids = tuple(request_ids)
        for request_id in ids:
            self.requests.pop(request_id, None)
        self.log.add("abort", ids)
        self.on_abort(ids)
        return []

    def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
        self.log.add("utility", "reset_prefix_cache")
        return True

    def update_draft_token_ids(self, draft_token_ids) -> None:
        pass

    def update_draft_token_ids_in_output(self, draft_token_ids, output) -> None:
        pass

    def get_kv_connector(self):
        return None

    def get_ec_connector(self):
        return None

    def get_kv_cache_usage(self) -> float:
        return 0.0

    def make_stats(self, *args, **kwargs):
        return None

    def shutdown(self) -> None:
        pass


class ScriptedWorker:
    """Holds every request the executor broadcasts until the test releases it.

    A released request is passed, unopened, to the real worker-side code, which
    calls `execute_model` / `sample_tokens` below and puts the reply on the real
    response queue.
    """

    def __init__(self, log: EventLog, two_calls_per_step: bool) -> None:
        self.log = log
        self.two_calls_per_step = two_calls_per_step
        self.lock = threading.Lock()
        self.held: deque[Any] = deque()
        self.sent = 0
        self.release_at_once = False
        # Called in the engine thread with the number of requests sent so far.
        self.on_sent = lambda count: None

        self.response_writer = MessageQueue(
            n_reader=1, n_local_reader=1, max_chunk_bytes=1024 * 1024, max_chunks=8
        )
        self.response_reader = MessageQueue.create_from_handle(
            self.response_writer.export_handle(), rank=0
        )
        self.response_writer.wait_until_ready()
        self.response_reader.wait_until_ready()

        self.proc: Any = WorkerProc.__new__(WorkerProc)
        self.proc.rank = 0
        self.proc.use_async_scheduling = False
        self.proc.worker_response_mq = self.response_writer
        self.proc.worker = self

    # -- broadcast queue interface used by the executor ---------------------
    def enqueue(self, request: Any, *args: Any, **kwargs: Any) -> None:
        with self.lock:
            self.held.append(request)
            self.sent += 1
            count = self.sent
            release = self.release_at_once
        self.log.add("rpc", count)
        self.on_sent(count)
        if release:
            self.release(1)

    # -- worker methods called through WorkerProc._execute_worker_rpc -----------
    def execute_model(self, scheduler_output):
        if self.two_calls_per_step:
            return None
        return f"out-{scheduler_output.step}"

    def sample_tokens(self, grammar_output):
        self._sampled = getattr(self, "_sampled", 0) + 1
        return f"out-{self._sampled}"

    def take_draft_token_ids(self):
        return None

    # -- test controls ----------------------------------------------------------
    def release(self, n: int) -> None:
        for _ in range(n):
            with self.lock:
                if not self.held:
                    return
                request = self.held.popleft()
            self.proc._execute_worker_rpc(request)

    def release_everything_from_now_on(self) -> None:
        with self.lock:
            self.release_at_once = True
            n = len(self.held)
        self.release(n)

    def close(self) -> None:
        for mq in (self.response_reader, self.response_writer):
            with contextlib.suppress(Exception):
                mq.shutdown()


class PlainFutureExecutor:
    """An executor whose futures are plain `concurrent.futures.Future` objects,
    like those of the single-process executor. The test completes them."""

    def __init__(self, log: EventLog) -> None:
        self.log = log
        self.futures: list[Future] = []

    def execute_model(self, scheduler_output, non_block: bool = False):
        assert non_block
        future: Future = Future()
        self.futures.append(future)
        self.log.add("rpc", len(self.futures))
        return future

    def sample_tokens(self, grammar_output, non_block: bool = False):
        raise AssertionError("not expected: execute_model returned the output")

    def take_draft_token_ids(self):
        return None

    def shutdown(self) -> None:
        pass


class Rig:
    """One engine, its scripted worker, and the client side of its queues.

    mode "plain":  no batch queue (`EngineCore.step`); the worker answers
                   `execute_model` with the step's output. One call per step.
    mode "queued": batch queue of size 2 (`step_with_batch_queue`), as used with
                   asynchronous scheduling; the worker answers `execute_model`
                   with None and `sample_tokens` with the step's output. Two
                   calls per step, and the engine sends the calls of the next
                   step before it waits for the output of the current one.
    """

    def __init__(self, mode: str, plain_futures: bool = False) -> None:
        assert mode in ("plain", "queued")
        assert not plain_futures or mode == "plain"
        self.mode = mode
        self.log = EventLog()
        self.scheduler = RecordingScheduler(self.log)
        self.worker = ScriptedWorker(self.log, two_calls_per_step=mode == "queued")
        self.failure_callback = None
        self.thread_error: BaseException | None = None
        self.replied_steps = 0

        executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
        executor.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(enable_fault_tolerance=False)
        )
        executor.is_failed = False
        executor.output_rank = 0
        executor.world_size = 1
        executor.futures_queue = deque()
        executor.rpc_broadcast_mq = self.worker
        executor.response_mqs = [self.worker.response_reader]
        executor.kv_output_aggregator = None
        executor.ec_output_aggregator = None
        self.executor = PlainFutureExecutor(self.log) if plain_futures else executor

        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                enable_fault_tolerance=False,
                data_parallel_external_lb=False,
                data_parallel_rank_local=None,
            ),
            model_config=SimpleNamespace(checkpoint_prepare_on_startup=False),
            observability_config=SimpleNamespace(
                enable_logging_iteration_details=False
            ),
            shutdown_timeout=0,
        )
        rig = self

        def engine_core_init(
            self,
            vllm_config,
            executor_class,
            log_stats,
            executor_fail_callback=None,
            include_finished_set=False,
        ):
            # The attributes EngineCore.__init__ sets that the loop uses.
            self.vllm_config = vllm_config
            self.log_stats = log_stats
            self._weight_version = "default"
            self.model_executor = rig.executor
            rig.failure_callback = executor_fail_callback
            self.structured_output_manager = None
            self.scheduler = rig.scheduler
            self.use_spec_decode = False
            self.check_for_draft_tokens = False
            self.mm_receiver_cache = None
            self.batch_queue_size = 2 if rig.mode == "queued" else 1
            self.batch_queue = (
                deque(maxlen=self.batch_queue_size) if rig.mode == "queued" else None
            )
            self.is_mm_encoder_only = False
            self.is_pooling_model = False
            self.request_block_hasher = None
            self.prefix_hash_config = None
            self.step_fn = (
                self.step if self.batch_queue is None else self.step_with_batch_queue
            )
            self.async_scheduling = rig.mode == "queued"
            self.aborts_queue = queue.Queue()
            self._idle_state_callbacks = []

        @contextlib.contextmanager
        def perform_handshakes(self, *args, **kwargs):
            yield SimpleNamespace(
                inputs=[],
                outputs=[],
                coordinator_input=None,
                coordinator_output=None,
                frontend_stats_publish_address=None,
            )

        def process_input_sockets(
            self, input_addresses, coord_input_address, identity, ready_event
        ):
            ready_event.set()

        def process_output_sockets(self, *args, **kwargs):
            return

        with (
            mock.patch.object(EngineCore, "__init__", engine_core_init),
            mock.patch.object(EngineCoreProc, "_perform_handshakes", perform_handshakes),
            mock.patch.object(
                EngineCoreProc, "process_input_sockets", process_input_sockets
            ),
            mock.patch.object(
                EngineCoreProc, "process_output_sockets", process_output_sockets
            ),
        ):
            self.engine = EngineCoreProc(
                vllm_config,
                local_client=True,
                handshake_address="unused",
                executor_class=MultiprocExecutor,
                log_stats=False,
            )

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.engine.run_busy_loop()
        except BaseException as e:  # SystemExit is the normal end
            self.thread_error = e
        self.log.add("engine_stopped", type(self.thread_error).__name__)

    # -- the client side ---------------------------------------------------------
    @staticmethod
    def request(request_id: str):
        return SimpleNamespace(
            request_id=request_id,
            client_index=0,
            pooling_params=None,
            kv_transfer_params=None,
            ec_transfer_params=None,
            abort_immediately=False,
        )

    def add(self, request_id: str) -> None:
        self.engine.input_queue.put_nowait((ADD, (self.request(request_id), 0)))

    def abort(self, *request_ids: str) -> None:
        # The input socket thread puts aborts on both queues.
        self.engine.aborts_queue.put_nowait(list(request_ids))
        self.engine.input_queue.put_nowait((ABORT, list(request_ids)))

    def utility(self, call_id: int, method: str = "reset_prefix_cache") -> None:
        self.engine.input_queue.put_nowait((UTILITY, (0, call_id, method, ())))

    def other_input(self) -> None:
        self.engine.input_queue.put_nowait((START_DP_WAVE, (1, 0)))

    def utility_results(self) -> list[int]:
        """Call ids of the utility answers the engine has produced so far."""
        with self.engine.output_queue.mutex:
            items = list(self.engine.output_queue.queue)
        ids = []
        for item in items:
            if isinstance(item, tuple) and len(item) == 2:
                out = getattr(item[1], "utility_output", None)
                if out is not None:
                    ids.append(out.call_id)
        return ids

    def step_outputs(self) -> list[tuple[int, Any]]:
        """(step, value) of the step outputs the engine has put on its output queue."""
        with self.engine.output_queue.mutex:
            items = list(self.engine.output_queue.queue)
        return [
            (item[1].step, item[1].value)
            for item in items
            if isinstance(item, tuple) and hasattr(item[1], "step")
        ]

    # -- the worker side --------------------------------------------------------
    def calls_sent_when_waiting_for(self, step: int) -> int:
        """Number of calls the executor has sent when the engine starts to wait
        for the output of `step` (steps count from 1; requests present)."""
        return step if self.mode == "plain" else 2 * step + 2

    def wait_until_waiting_for(self, step: int, timeout: float = PATIENCE_S) -> float:
        """Block until the engine has sent everything it sends before waiting for
        the output of `step`. Returns the time at which the last call was sent."""
        n = self.calls_sent_when_waiting_for(step)
        i = self.log.wait_for("rpc", lambda count: count == n, timeout)
        assert i is not None, (
            f"engine never got as far as waiting for step {step}: {self.log.kinds()}"
        )
        return self.log.time_of(i)

    def when_waiting_for(self, step: int, action) -> None:
        """Run `action` in the engine thread just before it starts to wait for
        the output of `step`."""
        n = self.calls_sent_when_waiting_for(step)
        previous = self.worker.on_sent

        def on_sent(count: int) -> None:
            previous(count)
            if count == n:
                action()

        self.worker.on_sent = on_sent

    def reply(self, step: int, part: str = "all") -> int:
        """Let the worker's answer(s) for `step` arrive. Returns the index of the
        log marker written just before the first answer is released."""
        marker = self.log.add("reply", (step, part))
        if self.mode == "plain":
            self.worker.release(1)
        elif part == "all":
            self.worker.release(2)
        else:
            self.worker.release(1)
        return marker

    def wait_output(self, step: int, timeout: float = PATIENCE_S) -> int:
        i = self.log.wait_for("output", lambda v: v[0] == step, timeout)
        assert i is not None, f"no output for step {step}: {self.log.kinds()}"
        return i

    def engine_cpu_seconds(self) -> float:
        """CPU time used so far by the engine thread."""
        return time.clock_gettime(time.pthread_getcpuclockid(self.thread.ident))

    # -- shutdown -----------------------------------------------------------------
    def close(self) -> None:
        try:
            if self.thread.is_alive():
                self.engine.shutdown_state = EngineShutdownState.REQUESTED
                self.worker.release_everything_from_now_on()
                self.engine.input_queue.put_nowait((WAKEUP, None))
                deadline = time.monotonic() + 20
                while self.thread.is_alive() and time.monotonic() < deadline:
                    for future in list(getattr(self.executor, "futures", ())):
                        if not future.done():
                            future.set_result("unblocked at the end of the test")
                    self.thread.join(timeout=0.05)
        finally:
            self.worker.close()
