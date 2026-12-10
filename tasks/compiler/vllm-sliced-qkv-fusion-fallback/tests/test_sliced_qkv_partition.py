# SPDX-License-Identifier: Apache-2.0
"""Hidden check for the "q/k/v taken as adjacent slices" task.

The file is copied to ``tests/compile/passes/`` of the vLLM checkout before it
is run, so that it can use the repository's own ``tests.compile.backend``
helper (a small Inductor backend that runs a list of vLLM graph passes and
keeps the graph before and after them).

Three groups of tests:

1. Compiled-module tests (need one CUDA GPU). A tiny synthetic attention
   front end is compiled with the normal pass order. We compare its numeric
   output with an unoptimised run and check that the optimised operation is
   really present in the final graph. These tests never look at *how* the
   graph got there, so any correct fix is accepted.
2. Safety tests on hand-built graphs (CPU). ``SplitCoalescingPass`` is applied
   to small graphs and the graph is executed before and after; the outputs
   must be identical.
3. A wrong-result regression test for two splits along different dimensions.
"""

import operator

import pytest
import torch

import vllm
from tests.compile.backend import TestBackend
from vllm.compilation.passes.fusion.matcher_utils import (
    FLASHINFER_ROTARY_OP,
    ROTARY_OP,
)
from vllm.compilation.passes.fusion.qk_norm_rope_fusion import (
    FUSED_QK_ROPE_OP,
    QKNormRoPEFusionPass,
)
from vllm.compilation.passes.utility.noop_elimination import NoOpEliminationPass
from vllm.compilation.passes.utility.post_cleanup import PostCleanupPass
from vllm.compilation.passes.utility.scatter_split_replace import (
    ScatterSplitReplacementPass,
)
from vllm.compilation.passes.utility.split_coalescing import SplitCoalescingPass
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    ModelConfig,
    PassConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionType

needs_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda_alike()),
    reason="needs one CUDA GPU",
)

QKV_FORMS = ["split", "repeated_split", "slices", "slices_any_order"]


@pytest.fixture(autouse=True)
def _restore_torch_defaults():
    """The GPU tests change torch's default device and dtype; undo that."""
    yield
    torch.set_default_device("cpu")
    torch.set_default_dtype(torch.float32)


def take_qkv(qkv: torch.Tensor, q_size: int, kv_size: int, form: str):
    """Cut the concatenated projection output into q, k and v.

    All forms compute exactly the same three tensors."""
    sizes = [q_size, kv_size, kv_size]
    q_end = q_size
    k_end = q_end + kv_size
    v_end = k_end + kv_size
    if form == "split":
        q, k, v = qkv.split(sizes, dim=-1)
    elif form == "repeated_split":
        q, _, _ = qkv.split(sizes, dim=-1)
        _, k, _ = qkv.split(sizes, dim=-1)
        _, _, v = qkv.split(sizes, dim=-1)
    elif form == "slices":
        q = qkv[..., 0:q_end]
        k = qkv[..., q_end:k_end]
        v = qkv[..., k_end:v_end]
    elif form == "slices_any_order":
        v = qkv[..., k_end:v_end]
        q = qkv[..., 0:q_end]
        k = qkv[..., q_end:k_end]
    else:
        raise AssertionError(form)
    return q, k, v


# --------------------------------------------------------------------------
# 1a. q/k normalisation + rotary position embedding -> one fused operation
# --------------------------------------------------------------------------


class QKNormRoPEModel(torch.nn.Module):
    def __init__(
        self,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        is_neox: bool,
        vllm_config: VllmConfig,
        dtype: torch.dtype,
        qkv_form: str,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.qkv_form = qkv_form

        # Registers the layer geometry that the fusion pass reads.
        self.attn = Attention(
            num_heads=num_heads,
            head_size=head_dim,
            scale=1.0 / head_dim**0.5,
            num_kv_heads=num_kv_heads,
            cache_config=vllm_config.cache_config,
            prefix="model.layers.0.self_attn.attn",
            attn_type=AttentionType.DECODER,
        )
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)
        self.rotary_emb = RotaryEmbedding(
            head_dim,
            rotary_dim=head_dim,
            max_position_embeddings=4096,
            base=10000,
            is_neox_style=is_neox,
            dtype=dtype,
        )

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor):
        q, k, v = take_qkv(qkv, self.q_size, self.kv_size, self.qkv_form)
        q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v


@needs_gpu
@pytest.mark.parametrize("qkv_form", QKV_FORMS)
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qk_norm_rope_is_fused(qkv_form, is_neox, dtype):
    if not hasattr(torch.ops._C, "fused_qk_norm_rope"):
        pytest.skip("fused_qk_norm_rope custom op not available")

    torch.set_default_device(current_platform.device_type)
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)

    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype=dtype),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["+rms_norm", "+rotary_embedding"],
            pass_config=PassConfig(
                enable_qk_norm_rope_fusion=True,
                eliminate_noops=True,
            ),
        ),
    )

    with (
        set_current_vllm_config(vllm_config),
        vllm_config.kernel_config.ir_op_priority.set_priority(),
    ):
        model = QKNormRoPEModel(
            num_heads=16,
            num_kv_heads=4,
            head_dim=128,
            eps=1e-6,
            is_neox=is_neox,
            vllm_config=vllm_config,
            dtype=dtype,
            qkv_form=qkv_form,
        )

        # The order in which vLLM runs these passes.
        backend = TestBackend(
            NoOpEliminationPass(vllm_config),
            SplitCoalescingPass(vllm_config),
            QKNormRoPEFusionPass(vllm_config),
            PostCleanupPass(vllm_config),
        )
        # Reference run: same module, compiled without the optimisation passes.
        backend_plain = TestBackend(
            NoOpEliminationPass(vllm_config), PostCleanupPass(vllm_config)
        )

        num_tokens = 5
        qkv = torch.randn(num_tokens, model.q_size + 2 * model.kv_size)
        pos = torch.arange(num_tokens, dtype=torch.long, device=qkv.device)
        qkv_plain, pos_plain = qkv.clone(), pos.clone()

        torch._dynamo.mark_dynamic(qkv, 0)
        torch._dynamo.mark_dynamic(pos, 0)
        out = torch.compile(model, backend=backend)(qkv, pos)

        torch._dynamo.mark_dynamic(qkv_plain, 0)
        torch._dynamo.mark_dynamic(pos_plain, 0)
        out_plain = torch.compile(model, backend=backend_plain)(qkv_plain, pos_plain)

        # Behaviour: same numbers as the unoptimised module (the fused kernel
        # rounds slightly differently in half precision).
        tol = 2e-3 if dtype == torch.float16 else 1e-2
        for name, a, b in zip("qkv", out_plain, out):
            assert a.shape == b.shape, name
            torch.testing.assert_close(a, b, atol=tol, rtol=tol, msg=f"{name} differs")

        # Property: the fused operation is really used, and the separate
        # rotary-embedding call it replaces is gone.
        assert backend.op_count(FUSED_QK_ROPE_OP) == 1, (
            f"qkv_form={qkv_form}: the fused QK-norm + RoPE operation is not "
            "in the final graph; the slow separate operations are still used"
        )
        assert backend.op_count(ROTARY_OP) == 0
        assert backend.op_count(FLASHINFER_ROTARY_OP) == 0


# --------------------------------------------------------------------------
# 1b. in-place rotary embedding: no write-back + re-read of the whole tensor
# --------------------------------------------------------------------------


class RoPEOnlyModel(torch.nn.Module):
    def __init__(self, num_heads, num_kv_heads, head_size, dtype):
        super().__init__()
        self.q_size = num_heads * head_size
        self.kv_size = num_kv_heads * head_size
        self.rotary_emb = RotaryEmbedding(
            head_size,
            rotary_dim=head_size,
            max_position_embeddings=4096,
            base=10000,
            is_neox_style=True,
            dtype=dtype,
        )

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor):
        # Copy, so that the in-place rotation does not change the caller's tensor.
        qkv = qkv.clone()
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        return q + 1, k + 2, v + 3


def reread_parts_as_slices(graph: torch.fx.Graph) -> None:
    """Put the graph into the shape that newer PyTorch releases hand to vLLM.

    After an in-place operation on parts of a tensor, the graph writes the
    parts back (``slice_scatter``) and reads q, k and v again. The PyTorch
    version pinned by this checkout expresses each re-read as
    ``split_with_sizes`` + ``getitem``; newer releases express it as one
    ``aten.slice`` per part. This helper performs exactly that substitution
    (same values, same shapes) so the newer graph shape can be tested here.
    """
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target != torch.ops.aten.split_with_sizes.default:
            continue
        source = node.args[0]
        if source.target != torch.ops.aten.slice_scatter.default:
            continue
        sizes = list(node.args[1])
        dim = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", 0)
        if dim < 0:
            dim += source.meta["val"].dim()
        starts = [sum(sizes[:i]) for i in range(len(sizes))]
        for user in list(node.users):
            assert user.target == operator.getitem
            index = user.args[1]
            with graph.inserting_before(user):
                part = graph.call_function(
                    torch.ops.aten.slice.Tensor,
                    args=(source, dim, starts[index], starts[index] + sizes[index]),
                )
            part.meta = dict(user.meta)
            user.replace_all_uses_with(part)
            graph.erase_node(user)
        graph.erase_node(node)


@needs_gpu
@pytest.mark.parametrize("reread", ["split", "slices"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rope_write_back_is_removed(reread, dtype):
    torch.set_default_device(current_platform.device_type)
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)

    num_heads, num_kv_heads, head_size = 8, 4, 64
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["+rotary_embedding"],
        ),
    )
    with set_current_vllm_config(vllm_config):
        # The order in which vLLM runs these two passes.
        passes = [
            SplitCoalescingPass(vllm_config),
            ScatterSplitReplacementPass(vllm_config),
        ]
        if reread == "slices":
            passes.insert(0, reread_parts_as_slices)
        backend = TestBackend(*passes)
        model = RoPEOnlyModel(num_heads, num_kv_heads, head_size, dtype)

        num_tokens = 5
        qkv = torch.randn(num_tokens, model.q_size + 2 * model.kv_size, dtype=dtype)
        pos = torch.arange(num_tokens, dtype=torch.long)
        expected = model(qkv.clone(), pos.clone())

        torch._dynamo.mark_dynamic(qkv, 0)
        torch._dynamo.mark_dynamic(pos, 0)
        actual = torch.compile(model, backend=backend)(qkv, pos)

        # Behaviour: same numbers as the uncompiled module.
        for name, a, b in zip("qkv", expected, actual):
            torch.testing.assert_close(a, b, msg=f"{name} differs")

        # Property: the rotated q and k are used directly instead of being
        # written back into the big tensor and cut out of it again.
        assert backend.op_count(torch.ops.aten.slice_scatter.default, before=True) > 0
        assert backend.op_count(torch.ops.aten.slice_scatter.default) == 0, (
            f"re-read as {reread}: the write-back of q/k into the qkv tensor "
            "is still in the final graph"
        )


# --------------------------------------------------------------------------
# 2. Safety: the pass must never change what a graph computes
# --------------------------------------------------------------------------


def _meta(shape):
    return torch.empty(shape, device="meta")


def _run_pass(graph: torch.fx.Graph) -> None:
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(),
        )
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        SplitCoalescingPass(vllm_config)(graph)


def _flatten(out):
    if isinstance(out, torch.Tensor):
        return [out]
    flat = []
    for item in out:
        flat.extend(_flatten(item))
    return flat


def _check_pass_keeps_results(graph: torch.fx.Graph, *inputs: torch.Tensor) -> None:
    """Execute the graph, run the pass, execute again, compare exactly."""
    before = _flatten(torch.fx.GraphModule(torch.nn.Module(), graph)(*inputs))
    before = [t.clone() for t in before]

    _run_pass(graph)
    graph.lint()

    after = _flatten(torch.fx.GraphModule(torch.nn.Module(), graph)(*inputs))
    assert len(before) == len(after)
    for i, (a, b) in enumerate(zip(before, after)):
        assert a.shape == b.shape, f"output {i}: shape {b.shape} != {a.shape}"
        assert torch.equal(a, b), f"output {i}: values changed"


def _slice_graph(shape, dim, ranges) -> torch.fx.Graph:
    """``ranges`` is a list of (start, end, step) slices of one input along dim."""
    graph = torch.fx.Graph()
    source = graph.placeholder("x")
    source.meta["val"] = _meta(shape)
    outs = []
    for start, end, step in ranges:
        node = graph.call_function(
            torch.ops.aten.slice.Tensor, args=(source, dim, start, end, step)
        )
        out_shape = list(shape)
        out_shape[dim] = len(range(start, min(end, shape[dim]), step))
        node.meta["val"] = _meta(out_shape)
        outs.append(node)
    graph.output(tuple(outs))
    return graph


@pytest.mark.parametrize(
    "dim, ranges",
    [
        pytest.param(-1, [(0, 4, 1), (4, 8, 1)], id="two_halves"),
        pytest.param(-1, [(0, 4, 1), (4, 6, 1), (6, 8, 1)], id="three_parts"),
        pytest.param(-1, [(6, 8, 1), (0, 4, 1), (4, 6, 1)], id="three_parts_unordered"),
        pytest.param(1, [(0, 4, 1), (4, 8, 1)], id="positive_dim"),
        pytest.param(0, [(0, 1, 1), (1, 2, 1)], id="first_dim"),
        pytest.param(-1, [(0, 3, 1), (4, 8, 1)], id="gap"),
        pytest.param(-1, [(0, 5, 1), (4, 8, 1)], id="overlap"),
        pytest.param(-1, [(1, 4, 1), (4, 8, 1)], id="missing_start"),
        pytest.param(-1, [(0, 4, 1), (4, 7, 1)], id="missing_end"),
        pytest.param(-1, [(0, 8, 1)], id="single_full_slice"),
        pytest.param(-1, [(0, 8, 2)], id="step_two"),
        pytest.param(-1, [(0, 8, 2), (1, 8, 2)], id="interleaved_step_two"),
        pytest.param(-1, [(0, 4, 1), (0, 4, 1), (4, 8, 1)], id="duplicate_slice"),
    ],
)
def test_pass_keeps_results_for_slices(dim, ranges):
    shape = (2, 8)
    graph = _slice_graph(shape, dim, ranges)
    _check_pass_keeps_results(graph, torch.randn(shape))


def test_pass_keeps_results_for_slices_on_two_dims():
    """Two complete partitions of the same input, along different dimensions."""
    graph = torch.fx.Graph()
    source = graph.placeholder("x")
    source.meta["val"] = _meta((8, 8))
    outs = []
    for dim, shape in ((0, (4, 8)), (1, (8, 4))):
        for start, end in ((0, 4), (4, 8)):
            node = graph.call_function(
                torch.ops.aten.slice.Tensor, args=(source, dim, start, end)
            )
            node.meta["val"] = _meta(shape)
            outs.append(node)
    graph.output(tuple(outs))
    _check_pass_keeps_results(graph, torch.randn(8, 8))


def test_pass_keeps_results_for_nested_slices():
    """A slice partition whose input is itself one part of a slice partition."""
    graph = torch.fx.Graph()
    source = graph.placeholder("x")
    source.meta["val"] = _meta((2, 8))

    def sl(src, start, end):
        node = graph.call_function(
            torch.ops.aten.slice.Tensor, args=(src, -1, start, end)
        )
        node.meta["val"] = _meta((2, end - start))
        return node

    outer_left = sl(source, 0, 4)
    outer_right = sl(source, 4, 8)
    inner_left = sl(outer_left, 0, 2)
    inner_right = sl(outer_left, 2, 4)
    graph.output((inner_left, inner_right, outer_right))
    _check_pass_keeps_results(graph, torch.randn(2, 8))


# --------------------------------------------------------------------------
# 3. Wrong result: equal-sized splits along different dimensions
# --------------------------------------------------------------------------


def _split_graph(dims) -> torch.fx.Graph:
    graph = torch.fx.Graph()
    source = graph.placeholder("x")
    source.meta["val"] = _meta((8, 8))
    outs = []
    for dim in dims:
        split = graph.call_function(
            torch.ops.aten.split_with_sizes.default, args=(source, [4, 4], dim)
        )
        part_shape = (4, 8) if dim in (0, -2) else (8, 4)
        split.meta["val"] = [_meta(part_shape), _meta(part_shape)]
        for index in range(2):
            item = graph.call_function(operator.getitem, args=(split, index))
            item.meta["val"] = _meta(part_shape)
            outs.append(item)
    graph.output(tuple(outs))
    return graph


@pytest.mark.parametrize("dims", [(0, 1), (1, 0), (-1, 0), (0, 0), (1, 1), (1, -1)])
def test_pass_keeps_results_for_splits(dims):
    graph = _split_graph(dims)
    _check_pass_keeps_results(graph, torch.randn(8, 8))


def test_repeated_identical_splits_are_still_merged():
    """Existing behaviour that must be kept: identical splits of one tensor
    (same sizes, same dimension) are merged into one."""
    graph = _split_graph((1, 1, -1))
    _run_pass(graph)
    graph.lint()
    splits = [
        n for n in graph.nodes if n.target == torch.ops.aten.split_with_sizes.default
    ]
    assert len(splits) == 1
