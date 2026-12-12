"""Shared helpers for the hidden tests of this task.

Everything here uses names that exist in the starting code. The router under
test is a real ``MultiTokenizerRouter`` built through its constructor and
talked to over real ZeroMQ ipc sockets; the scheduler, the detokenizer and the
HTTP side of the tokenizer workers are stand-ins owned by the test.
"""

import asyncio
import os
import shutil
import tempfile
import time
import uuid
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import msgspec  # noqa: E402
import zmq  # noqa: E402

from sglang.srt.managers.io_struct import (  # noqa: E402
    AbortReq,
    BatchStrOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    GenerateReqInput,
    RequestOutputStats,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    sock_recv,
    sock_send,
)
from sglang.srt.managers.load_snapshot import (  # noqa: E402
    pushed_counts_path,
    shm_path_for,
)
from sglang.srt.managers.multi_tokenizer_mixin import (  # noqa: E402
    MultiTokenizerRouter,
)
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.observability.req_time_stats import (  # noqa: E402
    APIServerReqTimeStats,
)
from sglang.srt.observability.request_logger import RequestLogger  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.server_args import PortArgs  # noqa: E402

# How long to wait for a message that must arrive. Generous on purpose: the
# only cost is a slower failure.
ARRIVE_TIMEOUT = 8.0
# Extra time given to a message that must NOT arrive, after a later message
# sent on the same socket has already come through.
QUIET_TIME = 0.4


def install_server_args(case, **overrides):
    override = get_context().override_server_args(
        speculative_algorithm=None, **overrides
    )
    override.install()
    case.addCleanup(override.restore)


# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------


def tokenized_generate(rid):
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1, 2, 3]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=0,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


def tokenized_embedding(rid):
    return TokenizedEmbeddingReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1, 2, 3]),
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
    )


def generate_batch(rids):
    return BatchTokenizedGenerateReqInput(batch=[tokenized_generate(r) for r in rids])


def embedding_batch(rids):
    return BatchTokenizedEmbeddingReqInput(
        batch=[tokenized_embedding(r) for r in rids]
    )


def scheduler_abort_output(rid, worker_ipc):
    """What the scheduler sends back for a request it aborted."""
    return AbortReq(
        rid=rid,
        http_worker_ipc=worker_ipc,
        finished_reason={"type": "abort", "message": "Aborted"},
        abort_message="Aborted",
    )


def batch_str_output(rid, worker_ipc, finished_reason):
    """A detokenizer output batch holding one request.

    Built by looking at the struct's fields, so that it keeps working if the
    struct gains fields with defaults.
    """
    stats = RequestOutputStats(
        prompt_tokens=0,
        cached_tokens=0,
        cached_tokens_details=None,
        retraction_count=0,
        image_tokens=0,
        audio_tokens=0,
        video_tokens=0,
        time_stats=None,
    )
    ints = {
        "completion_tokens",
        "reasoning_tokens",
        "spec_verify_ct",
        "spec_accepted_drafts",
        "spec_num_correct_drafts",
    }
    optional = {
        "output_hidden_states",
        "routed_experts",
        "indexer_topk",
        "placeholder_tokens_idx",
        "placeholder_tokens_val",
    }
    kwargs = {}
    for f in msgspec.structs.fields(BatchStrOutput):
        if f.name == "rids":
            kwargs[f.name] = [rid]
        elif f.name == "http_worker_ipcs":
            kwargs[f.name] = [worker_ipc]
        elif f.name == "finished_reasons":
            kwargs[f.name] = [finished_reason]
        elif f.name == "output_strs":
            kwargs[f.name] = ["hello"]
        elif f.name == "output_ids_flat":
            kwargs[f.name] = array("q")
        elif f.name == "output_ids_offsets":
            kwargs[f.name] = [0, 0]
        elif f.name == "request_stats":
            kwargs[f.name] = [stats]
        elif f.name in ints:
            kwargs[f.name] = [0]
        elif f.name == "output_token_entropy_val":
            kwargs[f.name] = [0.0]
        elif f.name in optional:
            kwargs[f.name] = [None]
        elif f.name == "output_token_sampling_mask":
            kwargs[f.name] = None
        elif (
            f.default is not msgspec.NODEFAULT
            or f.default_factory is not msgspec.NODEFAULT
        ):
            continue
        else:
            kwargs[f.name] = [[]]
    return BatchStrOutput(**kwargs)


def describe(obj):
    """(type name, rid or tuple of rids) -- what the assertions compare."""
    if obj is None:
        return None
    if isinstance(obj, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)):
        return (type(obj).__name__, tuple(req.rid for req in obj))
    if isinstance(obj, AbortReq) and obj.abort_all:
        return ("AbortReq", "<all>")
    return (type(obj).__name__, getattr(obj, "rid", None))


# --------------------------------------------------------------------------
# A tokenizer worker's TokenizerManager, built without __init__ the way the
# repository's own unit tests build it, then given init_running_status().
# --------------------------------------------------------------------------


def make_tokenizer_manager():
    tm = TokenizerManager.__new__(TokenizerManager)
    # Per-instance request state. A solution that adds such state is told (in
    # the instruction) to create it here.
    tm.init_running_status()
    tm.server_args = MagicMock()
    tm.mm_processor = None
    tm._config_updates = []
    tm.server_args.enable_trace = False
    tm.server_args.enable_metrics = False
    tm.server_args.enable_lora = False
    tm.server_args.speculative_algorithm = None
    tm.server_args.incremental_streaming_output = False
    tm.server_args.skip_tokenizer_init = False
    tm.server_args.batch_notify_size = 1
    tm.server_args.weight_version = "1"
    tm.server_args.crash_dump_folder = ""
    tm.server_args.dp_size = 1
    tm.disaggregation_mode = "none"
    tm.enable_metrics = False
    tm.enable_trace = False
    tm.enable_lora = False
    tm.incremental_streaming_output = False
    tm.allow_auto_truncate = False
    tm.skip_tokenizer_init = False
    tm.dump_requests_folder = ""
    tm.crash_dump_folder = ""
    tm.send_to_scheduler = MagicMock()
    tm.tokenizer_ipc_name = None
    tm.pushed_to_ranks = None
    return tm


class _DummyAsyncCM:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def make_tokenizer_manager_for_generate():
    """A manager whose generate_request can run up to the dispatch, with the
    dispatch itself recorded instead of sent."""
    tm = make_tokenizer_manager()
    tm.server_args.language_only = False
    tm.server_args.tokenizer_worker_num = 1
    tm.server_args.enable_strict_thinking = False
    tm.auto_create_handle_loop = Mock()
    tm._set_default_priority = Mock()
    tm.request_logger = RequestLogger(
        log_requests=False,
        log_requests_level=2,
        log_requests_format="text",
        log_requests_target=None,
    )
    tm.tokenizer = None
    tm.is_pause = False
    tm.is_pause_cond = asyncio.Condition()
    tm._elastic_shrink_pause_event = asyncio.Event()
    tm._elastic_shrink_pause_event.set()
    tm.model_update_lock = Mock()
    tm.model_update_lock.reader_lock = _DummyAsyncCM()
    tm.request_metrics_exporter_manager = Mock()
    tm.request_metrics_exporter_manager.exporter_enabled.return_value = False
    tm._validate_and_resolve_lora = AsyncMock(return_value=None)
    tm._dispatch_to_scheduler = Mock()
    tm.cuda_vmm_feature_transport = Mock()
    tm.cuda_vmm_feature_transport.prepare_for_dispatch_async = AsyncMock(
        return_value=[]
    )
    tm.positional_embeds_transport = Mock()
    tm.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=Mock())
    return tm


def register_request(tm, rid):
    """Make ``tm`` hold ``rid`` as a request that it has accepted."""
    obj = Mock(spec=GenerateReqInput)
    obj.rid = rid
    obj.stream = False
    obj.return_logprob = False
    obj.return_routed_experts = False
    obj.return_sampling_mask = False
    obj.lora_path = None
    obj.log_metrics = False
    state = ReqState(
        out_list=[],
        finished=False,
        event=asyncio.Event(),
        obj=obj,
        time_stats=APIServerReqTimeStats(),
    )
    tm.rid_to_state[rid] = state
    return state


# --------------------------------------------------------------------------
# One router with stand-ins around it.
# --------------------------------------------------------------------------


class RouterBench:
    """A real MultiTokenizerRouter between two stand-in tokenizer workers
    ("a" and "b") and a stand-in scheduler and detokenizer.

        worker a --+                       +--> scheduler (self.recv_scheduler)
                   +--> router (real) -----+
        worker b --+        ^
                            +---- detokenizer (self.send_output)
    """

    def __init__(self, case):
        install_server_args(case, tokenizer_worker_num=2)
        self.case = case
        self.dir = tempfile.mkdtemp(prefix="eab-")
        self.instance_id = "eab" + uuid.uuid4().hex[:10]
        self.port_args = PortArgs(
            tokenizer_ipc_name=self._ipc("to_router_from_detok"),
            scheduler_input_ipc_name=self._ipc("scheduler"),
            detokenizer_ipc_name=self._ipc("detok"),
            nccl_port=0,
            metrics_ipc_name=self._ipc("metrics"),
            tokenizer_worker_ipc_name=self._ipc("to_router_from_workers"),
            decoupled_spec_ipc_config=None,
            instance_id=self.instance_id,
        )
        self.router = MultiTokenizerRouter(SimpleNamespace(), self.port_args)
        self.ctx = zmq.Context()
        self._sockets = []

        self.scheduler = self._socket(zmq.PULL)
        self.scheduler.connect(self.port_args.scheduler_input_ipc_name)
        self.detokenizer = self._socket(zmq.PUSH)
        self.detokenizer.connect(self.port_args.tokenizer_ipc_name)

        self.workers = {}
        self.worker_ipc = {}
        self.worker_inbox = {}
        for name in ("a", "b"):
            ipc = self._ipc(f"worker_{name}")
            inbox = self._socket(zmq.PULL)
            inbox.bind(ipc)
            tm = make_tokenizer_manager()
            tm.tokenizer_ipc_name = ipc
            tm.send_to_scheduler = self._socket(zmq.PUSH)
            tm.send_to_scheduler.connect(self.port_args.tokenizer_worker_ipc_name)
            self.workers[name] = tm
            self.worker_ipc[name] = ipc
            self.worker_inbox[name] = inbox
        case.addCleanup(self.close)

    def _ipc(self, name):
        return f"ipc://{self.dir}/{name}"

    def _socket(self, kind):
        sock = self.ctx.socket(kind)
        sock.setsockopt(zmq.LINGER, 0)
        self._sockets.append(sock)
        return sock

    # -- actions ----------------------------------------------------------

    def abort(self, worker, rid):
        """The HTTP side of ``worker`` asks to abort ``rid``."""
        self.workers[worker].abort_request(rid)

    def abort_all(self, worker):
        self.workers[worker].abort_request(abort_all=True)

    def dispatch(self, worker, obj):
        """``worker`` sends a tokenized request (or batch) towards the scheduler."""
        self.workers[worker]._dispatch_to_scheduler(obj)

    def send_output(self, obj):
        """The detokenizer side sends an output to the router."""
        sock_send(self.detokenizer, obj)

    # -- observations -----------------------------------------------------

    @staticmethod
    def _recv(sock, timeout):
        if sock.poll(int(timeout * 1000)):
            return sock_recv(sock)
        return None

    def recv_scheduler(self, timeout=ARRIVE_TIMEOUT):
        """Next message the scheduler receives, or None after ``timeout``."""
        return self._recv(self.scheduler, timeout)

    def recv_worker(self, worker, timeout=ARRIVE_TIMEOUT):
        return self._recv(self.worker_inbox[worker], timeout)

    def expect_scheduler(self, expected, what):
        got = describe(self.recv_scheduler())
        self.case.assertEqual(got, expected, what)

    def scheduler_until_marker(self, worker="a"):
        """Send one extra generate on ``worker``'s socket and return what the
        scheduler received before it, as ``describe`` tuples.

        The router handles one worker message at a time, so whatever it sends
        because of earlier messages from that socket comes out first. A short
        quiet period afterwards catches anything sent late.
        """
        marker = "marker-" + uuid.uuid4().hex[:8]
        self.dispatch(worker, tokenized_generate(marker))
        seen = []
        deadline = time.monotonic() + ARRIVE_TIMEOUT
        while True:
            obj = self.recv_scheduler(max(0.0, deadline - time.monotonic()))
            if obj is None:
                self.case.fail(
                    f"the scheduler never received a later request; got {seen}"
                )
            if describe(obj) == ("TokenizedGenerateReqInput", marker):
                break
            seen.append(describe(obj))
        late = self.recv_scheduler(QUIET_TIME)
        if late is not None:
            seen.append(describe(late))
        return seen

    # -- teardown ---------------------------------------------------------

    def close(self):
        loop = getattr(self.router, "_loop", None)
        if loop is not None:
            for name in ("_task", "_handle_task"):
                fut = getattr(self.router, name, None)
                if fut is not None:
                    fut.cancel()
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
            thread = getattr(self.router, "_thread", None)
            if thread is not None:
                thread.join(timeout=5)
        for sock in self._sockets:
            sock.close(0)
        for name in ("send_to_scheduler", "receive_from_worker", "recv_from_detokenizer"):
            sock = getattr(self.router, name, None)
            try:
                sock.close(0)
            except Exception:
                pass
        for path in (pushed_counts_path(self.instance_id), shm_path_for(self.instance_id)):
            try:
                os.unlink(path)
            except OSError:
                pass
        shutil.rmtree(self.dir, ignore_errors=True)
