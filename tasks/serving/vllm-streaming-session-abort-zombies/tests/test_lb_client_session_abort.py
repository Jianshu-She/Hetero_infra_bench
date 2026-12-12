"""Hidden check, part 2: with several engine replicas behind the
load-balancing client (DPLBAsyncMPClient), aborting a streaming-input session
must remove it from whichever replica may still hold it.

The client's own constructor code runs; the constructor of its parent class
(which starts engine processes and opens sockets) is replaced, and so is the
low-level send function. The replicas are modelled by sets of session ids.
"""

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequestType
from vllm.v1.engine.core_client import DPAsyncMPClient, DPLBAsyncMPClient

from _helpers import make_core_request

NUM_ENGINES = 3


class _Done:
    """An awaitable that is already complete (like a finished socket send)."""

    def __await__(self):
        return iter(())


class Cluster:
    def __init__(self):
        self.engines = [bytes([i, 0]) for i in range(NUM_ENGINES)]
        self.live: dict[bytes, set[str]] = {e: set() for e in self.engines}
        self.aborts: dict[bytes, list[str]] = {e: [] for e in self.engines}
        self.adds: list[tuple[str, bytes]] = []

        cluster = self

        def parent_init(
            self,
            vllm_config,
            executor_class,
            log_stats,
            client_addresses=None,
            client_count=1,
            client_index=0,
            renderer=None,
        ):
            self.vllm_config = vllm_config
            self.client_index = client_index
            self.current_wave = 0
            self.engines_running = True
            self.core_engines = list(cluster.engines)
            self.core_engine = self.core_engines[0]
            self.lb_engines = [[0, 0, 0.0] for _ in self.core_engines]
            self.eep_scaling_cache = None
            # Background tasks count as already started.
            self.resources = SimpleNamespace(
                engine_dead=False,
                stats_update_task=object(),
                output_queue_task=object(),
            )

        with mock.patch.object(DPAsyncMPClient, "__init__", parent_init):
            self.client = DPLBAsyncMPClient(None, None, False)
        self.client._send_input = self._send_input

    def _send_input(self, request_type, request, engine=None):
        assert engine in self.live, f"message sent to unknown engine {engine!r}"
        if request_type == EngineCoreRequestType.ADD:
            self.adds.append((request.request_id, engine))
            self.live[engine].add(request.request_id)
        elif request_type == EngineCoreRequestType.ABORT:
            ids = list(request)
            self.aborts[engine].extend(ids)
            self.live[engine].difference_update(ids)
        return _Done()

    async def add(self, request_id: str, resumable: bool = False) -> bytes:
        await self.client.add_request_async(
            make_core_request(request_id, [1, 2, 3], resumable=resumable)
        )
        rid, engine = self.adds[-1]
        assert rid == request_id
        return engine

    async def engine_reports_finished(self, request_id: str):
        """The client reads an engine's message saying the request finished
        (called the way the client's output task calls it)."""
        await type(self.client).process_engine_outputs(
            self.client, EngineCoreOutputs(finished_requests={request_id})
        )

    def holders(self, request_id: str) -> list[bytes]:
        return [e for e, ids in self.live.items() if request_id in ids]

    def engines_sent_abort(self, request_id: str) -> list[bytes]:
        return [e for e, ids in self.aborts.items() if request_id in ids]


def run(coro):
    return asyncio.run(coro)


def test_ordinary_abort_goes_only_to_the_routed_engine():
    """Existing behaviour that must stay."""

    async def main():
        c = Cluster()
        engines = [await c.add(f"r{i}") for i in range(NUM_ENGINES)]
        assert sorted(engines) == sorted(c.engines), "requests are spread out"
        await c.client.abort_requests_async(["r1"])
        assert c.engines_sent_abort("r1") == [engines[1]]
        await c.client.abort_requests_async(["r0", "r2"])
        assert c.engines_sent_abort("r0") == [engines[0]]
        assert c.engines_sent_abort("r2") == [engines[2]]
        assert all(not ids for ids in c.live.values())

    run(main())


def test_abort_of_finished_or_unknown_ordinary_request_sends_nothing():
    """Existing behaviour that must stay."""

    async def main():
        c = Cluster()
        await c.add("r0")
        await c.engine_reports_finished("r0")
        await c.client.abort_requests_async(["r0"])
        await c.client.abort_requests_async(["never-seen"])
        await c.client.abort_requests_async(["r0", "never-seen"])
        assert all(not ids for ids in c.aborts.values())

    run(main())


def test_chunks_of_one_session_go_to_the_same_engine():
    """Existing behaviour that must stay."""

    async def main():
        c = Cluster()
        first = await c.add("s", resumable=True)
        await c.add("other-1")
        await c.add("other-2")
        assert await c.add("s", resumable=True) == first
        assert await c.add("s", resumable=False) == first

    run(main())


def test_abort_of_running_session_reaches_its_engine():
    """Existing behaviour that must stay: session still running, final
    request sent or not."""

    async def main():
        for final_sent in (False, True):
            c = Cluster()
            first = await c.add("s", resumable=True)
            if final_sent:
                await c.add("s", resumable=False)
            await c.client.abort_requests_async(["s"])
            assert first in c.engines_sent_abort("s")
            assert c.holders("s") == []

    run(main())


@pytest.mark.parametrize("with_other_requests", [False, True])
def test_abort_after_engine_ended_session_with_chunk_in_flight(with_other_requests):
    """Chunk 2 is sent while the session is, as far as the client knows,
    still running. The engine had already ended the session, so chunk 2 makes
    that engine start it again. Then the client reads the engine's 'finished'
    message, and the frontend aborts the session. The abort must reach the
    engine that holds the session."""

    async def main():
        c = Cluster()
        first = await c.add("s", resumable=True)
        others = {}
        if with_other_requests:
            for i in range(NUM_ENGINES):
                others[f"r{i}"] = await c.add(f"r{i}")
        # The engine ends the session by itself ...
        c.live[first].discard("s")
        # ... the next chunk is already on its way ...
        assert await c.add("s", resumable=True) == first
        # ... and only now does the client read the engine's message.
        await c.engine_reports_finished("s")
        assert c.holders("s") == [first]

        victim = "r1"
        ids = ["s", victim] if with_other_requests else ["s"]
        await c.client.abort_requests_async(ids)

        assert c.holders("s") == [], (
            "the session is still alive on an engine after it was aborted; "
            f"aborts sent per engine: {c.aborts}"
        )
        if with_other_requests:
            # Ordinary requests are still aborted on their own engine only,
            # and requests that were not named are not touched.
            assert c.engines_sent_abort(victim) == [others[victim]]
            for rid, engine in others.items():
                if rid != victim:
                    assert c.engines_sent_abort(rid) == []
                    assert c.holders(rid) == [engine]

    run(main())


def test_abort_after_chunk_sent_once_client_knew_session_ended():
    """The client has already read the engine's 'finished' message when one
    more chunk goes out, so the chunk may be routed to any engine. Aborting
    the session must remove it there too."""

    async def main():
        c = Cluster()
        first = await c.add("s", resumable=True)
        await c.add("r0")  # makes another engine look less busy
        c.live[first].discard("s")
        await c.engine_reports_finished("s")
        await c.add("s", resumable=True)
        assert len(c.holders("s")) == 1
        await c.client.abort_requests_async(["s"])
        assert c.holders("s") == []
        assert c.engines_sent_abort("r0") == []

    run(main())


def test_repeated_sessions_do_not_leave_sessions_behind():
    async def main():
        c = Cluster()
        for i in range(20):
            sid = f"s{i}"
            first = await c.add(sid, resumable=True)
            c.live[first].discard(sid)
            await c.add(sid, resumable=True)
            await c.engine_reports_finished(sid)
            await c.client.abort_requests_async([sid])
        assert all(not ids for ids in c.live.values()), c.live

    run(main())
