"""One tokenizer worker (no router): an abort that arrives before the request
has been accepted must still stop that request.

The manager is built without its constructor, as the repository's own unit
tests do, and its dispatch to the scheduler is recorded instead of sent.
"""

import asyncio
import unittest
from unittest.mock import MagicMock

from early_abort_helpers import (
    install_server_args,
    make_tokenizer_manager_for_generate,
)

from sglang.srt.managers.io_struct import AbortReq, GenerateReqInput


def _dispatched_requests(tm):
    """Everything handed to the scheduler except abort messages."""
    return [
        call.args[0]
        for call in tm._dispatch_to_scheduler.call_args_list
        if not isinstance(call.args[0], AbortReq)
    ]


def _prepare(tm, rid):
    obj = GenerateReqInput(text="prompt", rid=rid, sampling_params={})
    tokenized = MagicMock()
    tokenized.rid = rid
    tokenized.mm_inputs = None

    async def tokenize(_obj):
        return tokenized

    tm._tokenize_one_request = tokenize
    return obj, tokenized


async def _first_response(tm, rid, timeout=5):
    obj, _ = _prepare(tm, rid)
    return await asyncio.wait_for(tm.generate_request(obj).__anext__(), timeout=timeout)


async def _run_until_dispatched(tm, rid, timeout=5):
    """Start a request and return whether it was handed to the scheduler."""
    obj, tokenized = _prepare(tm, rid)
    task = asyncio.ensure_future(tm.generate_request(obj).__anext__())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        while loop.time() < deadline and not task.done():
            if any(o is tokenized for o in _dispatched_requests(tm)):
                return True
            await asyncio.sleep(0.01)
        return any(o is tokenized for o in _dispatched_requests(tm))
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


class SingleWorkerCase(unittest.TestCase):
    def setUp(self):
        install_server_args(self, tokenizer_worker_num=1)
        self.tm = make_tokenizer_manager_for_generate()


class TestSingleWorkerEarlyAbort(SingleWorkerCase):
    def test_abort_before_the_request_is_accepted_finishes_it(self):
        tm = self.tm
        tm.abort_request("early-1")
        out = asyncio.run(_first_response(tm, "early-1"))
        self.assertEqual(out["meta_info"]["id"], "early-1")
        self.assertEqual(out["meta_info"]["finish_reason"]["type"], "abort")
        self.assertNotIn("early-1", tm.rid_to_state)
        self.assertEqual(
            _dispatched_requests(tm), [], "an aborted request must not be dispatched"
        )

    def test_early_abort_is_used_once(self):
        tm = self.tm

        async def drive():
            tm.abort_request("early-2")
            out = await _first_response(tm, "early-2")
            self.assertEqual(out["meta_info"]["finish_reason"]["type"], "abort")
            # The identifier is reused by a new request: it must run.
            self.assertTrue(await _run_until_dispatched(tm, "early-2"))

        asyncio.run(drive())

    def test_early_abort_does_not_touch_other_requests(self):
        tm = self.tm

        async def drive():
            tm.abort_request("early-3")
            self.assertTrue(await _run_until_dispatched(tm, "bystander"))
            out = await _first_response(tm, "early-3")
            self.assertEqual(out["meta_info"]["finish_reason"]["type"], "abort")

        asyncio.run(drive())


class TestSingleWorkerGuards(SingleWorkerCase):
    """Already true on the starting code; must stay true."""

    def test_request_without_abort_is_dispatched(self):
        self.assertTrue(asyncio.run(_run_until_dispatched(self.tm, "plain-1")))

    def test_abort_all_does_not_stop_later_requests(self):
        tm = self.tm

        async def drive():
            tm.abort_request(abort_all=True)
            self.assertTrue(await _run_until_dispatched(tm, "after-all"))

        asyncio.run(drive())

    def test_empty_identifier_is_ignored(self):
        tm = self.tm

        async def drive():
            tm.abort_request("")
            self.assertTrue(await _run_until_dispatched(tm, "after-empty"))

        asyncio.run(drive())
        self.assertFalse(
            any(
                isinstance(c.args[0], AbortReq)
                for c in tm._dispatch_to_scheduler.call_args_list[:1]
            )
        )


if __name__ == "__main__":
    unittest.main()
