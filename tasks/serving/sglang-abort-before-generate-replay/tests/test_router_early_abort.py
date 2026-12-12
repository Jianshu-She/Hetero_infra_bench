"""Several tokenizer workers: an abort that reaches the router before the
request it names must still stop that request.

Each test builds a real MultiTokenizerRouter and watches what a stand-in
scheduler receives from it (see early_abort_helpers.RouterBench).
"""

import unittest

from early_abort_helpers import (
    RouterBench,
    batch_str_output,
    describe,
    embedding_batch,
    generate_batch,
    register_request,
    scheduler_abort_output,
    tokenized_embedding,
    tokenized_generate,
)

GEN = "TokenizedGenerateReqInput"
EMB = "TokenizedEmbeddingReqInput"
ABORT = "AbortReq"


class RouterCase(unittest.TestCase):
    def setUp(self):
        self.bench = RouterBench(self)

    def early_abort(self, rid, worker="b"):
        """Worker ``worker`` does not hold ``rid`` and is asked to abort it.

        Returns once the router has dealt with the abort. The starting code
        forwards such an abort to the scheduler at once and a fix has to keep
        doing so (the request may already be running), which is what tells the
        test that the router has seen it.
        """
        self.bench.abort(worker, rid)
        self.bench.expect_scheduler(
            (ABORT, rid),
            "an abort from a worker that does not hold the request must still "
            "be passed on to the scheduler",
        )

    def dispatch_and_see(self, worker, obj):
        self.bench.dispatch(worker, obj)
        self.bench.expect_scheduler(
            describe(obj), "a request must be passed on to the scheduler unchanged"
        )


class TestEarlyAbortReachesTheRequest(RouterCase):
    def test_abort_before_generate_is_sent_again_after_it(self):
        self.early_abort("r-early")
        self.dispatch_and_see("a", tokenized_generate("r-early"))
        again = self.bench.recv_scheduler()
        self.assertEqual(
            describe(again),
            (ABORT, "r-early"),
            "the scheduler dropped the first abort (it did not know the request "
            "yet), so it must get an abort for the request after the request",
        )
        self.assertFalse(again.abort_all)

    def test_same_worker_abort_before_its_own_generate(self):
        # The abort and the request can also come from the same worker: the
        # abort is handled while the request is still waiting to be accepted.
        self.early_abort("r-same", worker="a")
        self.dispatch_and_see("a", tokenized_generate("r-same"))
        self.bench.expect_scheduler((ABORT, "r-same"), "abort must follow the request")

    def test_only_the_named_request_is_aborted(self):
        self.early_abort("r-named")
        self.bench.dispatch("a", tokenized_generate("r-other-1"))
        self.bench.dispatch("a", tokenized_generate("r-named"))
        self.bench.dispatch("a", tokenized_generate("r-other-2"))
        self.assertEqual(
            self.bench.scheduler_until_marker("a"),
            [(GEN, "r-other-1"), (GEN, "r-named"), (ABORT, "r-named"), (GEN, "r-other-2")],
        )

    def test_early_abort_is_used_once(self):
        self.early_abort("r-once")
        self.dispatch_and_see("a", tokenized_generate("r-once"))
        self.bench.expect_scheduler((ABORT, "r-once"), "abort must follow the request")
        # A later request that reuses the identifier is a new request.
        self.bench.dispatch("a", tokenized_generate("r-once"))
        self.assertEqual(self.bench.scheduler_until_marker("a"), [(GEN, "r-once")])

    def test_two_early_aborts_for_one_request_give_one_abort(self):
        self.early_abort("r-twice", worker="b")
        self.early_abort("r-twice", worker="a")
        self.bench.dispatch("a", tokenized_generate("r-twice"))
        self.assertEqual(
            self.bench.scheduler_until_marker("a"),
            [(GEN, "r-twice"), (ABORT, "r-twice")],
        )

    def test_embedding_request(self):
        self.early_abort("e-early")
        self.dispatch_and_see("a", tokenized_embedding("e-early"))
        self.bench.expect_scheduler((ABORT, "e-early"), "abort must follow the request")

    def test_members_of_a_generate_batch(self):
        self.early_abort("b-0")
        self.early_abort("b-2")
        self.bench.dispatch("a", generate_batch(["b-0", "b-1", "b-2"]))
        seen = self.bench.scheduler_until_marker("a")
        self.assertEqual(
            seen[0], ("BatchTokenizedGenerateReqInput", ("b-0", "b-1", "b-2"))
        )
        self.assertEqual(sorted(seen[1:]), [(ABORT, "b-0"), (ABORT, "b-2")])

    def test_members_of_an_embedding_batch(self):
        self.early_abort("eb-1")
        self.bench.dispatch("a", embedding_batch(["eb-0", "eb-1"]))
        self.assertEqual(
            self.bench.scheduler_until_marker("a"),
            [("BatchTokenizedEmbeddingReqInput", ("eb-0", "eb-1")), (ABORT, "eb-1")],
        )

    def test_many_early_aborts_each_reach_their_request(self):
        rids = [f"m-{i}" for i in range(40)]
        for rid in rids:
            self.early_abort(rid)
        expected = []
        for rid in reversed(rids):
            self.bench.dispatch("a", tokenized_generate(rid))
            expected += [(GEN, rid), (ABORT, rid)]
        self.assertEqual(self.bench.scheduler_until_marker("a"), expected)


class TestRequestsThatMustNotBeAborted(RouterCase):
    """Guards: each of these already holds on the starting code and must keep
    holding. They fail for a fix that aborts too much."""

    def test_plain_traffic_is_forwarded_in_order(self):
        sent = [
            tokenized_generate("p-0"),
            tokenized_embedding("p-1"),
            generate_batch(["p-2", "p-3"]),
            tokenized_generate("p-4"),
        ]
        for obj in sent:
            self.bench.dispatch("a", obj)
        self.assertEqual(
            self.bench.scheduler_until_marker("a"), [describe(o) for o in sent]
        )

    def test_abort_for_a_running_request_is_forwarded_at_once(self):
        # The usual case: the request is already with the scheduler and the
        # abort arrives through another worker.
        self.dispatch_and_see("a", tokenized_generate("run-1"))
        self.bench.abort("b", "run-1")
        self.bench.expect_scheduler((ABORT, "run-1"), "abort must be forwarded")

    def test_abort_by_the_worker_that_holds_the_request(self):
        # Worker a has accepted the request but not sent it yet. It aborts it:
        # it tells the scheduler and, knowing the request is aborted, never
        # sends it. Nothing is left to do for that identifier, so a later
        # request reusing it must run.
        register_request(self.bench.workers["a"], "own-1")
        self.bench.abort("a", "own-1")
        self.bench.expect_scheduler((ABORT, "own-1"), "abort must be forwarded")
        self.bench.dispatch("a", tokenized_generate("own-1"))
        self.assertEqual(self.bench.scheduler_until_marker("a"), [(GEN, "own-1")])

    def test_abort_all_is_not_remembered(self):
        self.bench.abort_all("b")
        self.bench.expect_scheduler((ABORT, "<all>"), "abort-all must be forwarded")
        self.bench.dispatch("a", tokenized_generate("all-1"))
        self.bench.dispatch("a", generate_batch(["all-2", "all-3"]))
        self.assertEqual(
            self.bench.scheduler_until_marker("a"),
            [(GEN, "all-1"), ("BatchTokenizedGenerateReqInput", ("all-2", "all-3"))],
        )

    def _abort_took_effect_then_reuse(self, rid, output):
        # The request was running, the abort came through another worker and
        # the scheduler acted on it: an output for the request comes back.
        # After that the identifier is free again.
        self.dispatch_and_see("a", tokenized_generate(rid))
        self.bench.abort("b", rid)
        self.bench.expect_scheduler((ABORT, rid), "abort must be forwarded")
        self.bench.send_output(output)
        back = self.bench.recv_worker("a")
        self.assertIsNotNone(back, "the output must be routed to the worker")
        self.bench.dispatch("a", tokenized_generate(rid))
        self.assertEqual(self.bench.scheduler_until_marker("a"), [(GEN, rid)])

    def test_reuse_after_the_scheduler_answered_with_an_abort(self):
        self._abort_took_effect_then_reuse(
            "fx-1", scheduler_abort_output("fx-1", self.bench.worker_ipc["a"])
        )

    def test_reuse_after_an_output_batch_for_the_request(self):
        self._abort_took_effect_then_reuse(
            "fx-2",
            batch_str_output(
                "fx-2", self.bench.worker_ipc["a"], {"type": "abort", "message": "x"}
            ),
        )


if __name__ == "__main__":
    unittest.main()
