"""Helpers for the hidden check. Nothing here needs a network, a tokenizer
download, model weights or a GPU.

- CountingHistory: a read-only token history that counts how many elements
  are read from it. Asking for its length is free.
- FakeGrammar / FakeBackend: a tiny grammar with the interface the manager
  uses (StructuredOutputGrammar / allocate_token_bitmask).
- StubRequest: an object with exactly the request attributes the instruction
  lists.
- make_engine_reasoner(): a real engine-based reasoning parser of the
  repository, built on a stub tokenizer that only knows four marker tokens.
"""

from collections.abc import Sequence
from unittest.mock import MagicMock, Mock

import torch

from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar

# Marker token ids of the stub vocabulary.
THINK_START = 200
THINK_END = 201
TOOL_START = 202
TOOL_END = 203
VOCAB = {
    "<think>": THINK_START,
    "</think>": THINK_END,
    "<tool_call>": TOOL_START,
    "</tool_call>": TOOL_END,
}
FILLER = 9  # an ordinary token

MASK_WORDS = 4
FULL = -1  # a bitmask row full of -1 means "not constrained"


class CountingHistory(Sequence):
    """Token history that counts element reads. len() is free."""

    def __init__(self, data: list[int]) -> None:
        self._data = data  # shared with the test, which may append to it
        self.reads = 0

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, item):
        if isinstance(item, slice):
            out = self._data[item]
            self.reads += len(out)
            return out
        self.reads += 1
        return self._data[item]

    def __iter__(self):
        for value in self._data:
            self.reads += 1
            yield value

    def __reversed__(self):
        for value in reversed(self._data):
            self.reads += 1
            yield value

    def __contains__(self, value) -> bool:
        return any(v == value for v in self)

    def index(self, value, start=0, stop=None):
        stop = len(self._data) if stop is None else stop
        for i in range(start, stop):
            if self[i] == value:
                return i
        raise ValueError(value)

    def count(self, value) -> int:
        return sum(1 for v in self if v == value)


class FakeGrammar(StructuredOutputGrammar):
    """Accepts tokens from a fixed set. Its mask depends on how many tokens
    it has accepted, so a bitmask row shows the grammar state it was filled
    in."""

    def __init__(self, allowed) -> None:
        self.allowed = set(allowed)
        self.accepted: list[int] = []

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        if any(t not in self.allowed for t in tokens):
            return False
        self.accepted.extend(tokens)
        return True

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        out = []
        for t in tokens:
            if t not in self.allowed:
                break
            out.append(t)
        return out

    def rollback(self, num_tokens: int) -> None:
        assert 0 <= num_tokens <= len(self.accepted)
        if num_tokens:
            del self.accepted[-num_tokens:]

    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None:
        bitmask[batch_index].fill_(state_mask(len(self.accepted)))

    def is_terminated(self) -> bool:
        return False

    def reset(self) -> None:
        self.accepted.clear()


def state_mask(num_accepted: int) -> int:
    """Value every word of a constrained row has after `num_accepted` tokens."""
    return 1000 + num_accepted


class FakeBackend:
    def allocate_token_bitmask(self, max_num_seqs: int) -> torch.Tensor:
        return torch.full((max_num_seqs, MASK_WORDS), FULL, dtype=torch.int32)

    def destroy(self) -> None:
        pass


class StubStructuredRequest:
    def __init__(self, grammar, reasoner) -> None:
        self.grammar = grammar
        self.reasoner = reasoner
        self.reasoning_ended: bool | None = False
        self.reasoning_end_token_index: int | None = None
        self.reasoning_parser_kwargs = None


class StubRequest:
    """Only the attributes named in the instruction."""

    def __init__(self, request_id, all_token_ids, grammar, reasoner) -> None:
        self.request_id = request_id
        self.use_structured_output = True
        self.prompt_token_ids = [1, 2, 3]
        self.all_token_ids = all_token_ids
        self.num_computed_tokens = len(all_token_ids)
        self.num_output_placeholders = 0
        self.structured_output_request = StubStructuredRequest(grammar, reasoner)


def make_manager(num_spec_tokens: int = 8) -> StructuredOutputManager:
    model_config = Mock(spec=ModelConfig)
    model_config.skip_tokenizer_init = True
    model_config.get_vocab_size = Mock(return_value=MASK_WORDS * 32)
    model_config.is_diffusion = False
    scheduler_config = Mock(spec=SchedulerConfig)
    scheduler_config.max_num_seqs = 8
    vllm_config = Mock(spec=VllmConfig)
    vllm_config.model_config = model_config
    vllm_config.scheduler_config = scheduler_config
    vllm_config.structured_outputs_config = Mock()
    vllm_config.structured_outputs_config.reasoning_parser = None
    vllm_config.structured_outputs_config.reasoning_parser_plugin = None
    vllm_config.structured_outputs_config.enable_in_reasoning = False
    vllm_config.speculative_config = None
    vllm_config.num_speculative_tokens = num_spec_tokens
    manager = StructuredOutputManager(vllm_config)
    manager.tokenizer = Mock()
    manager.backend = FakeBackend()
    return manager


def make_stub_tokenizer() -> MagicMock:
    """Same shape as the repository's tests/parser/engine/conftest.py helper."""
    id_to_text = {v: k for k, v in VOCAB.items()}
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1, 2, 3]
    tokenizer.get_vocab.return_value = dict(VOCAB)
    tokenizer.decode.side_effect = lambda ids: "".join(
        id_to_text.get(i, chr(i) if i < 128 else f"<{i}>") for i in ids
    )
    tokenizer.all_special_tokens = list(VOCAB.keys())
    tokenizer.all_special_ids = list(VOCAB.values())
    return tokenizer


def make_engine_reasoner(name: str = "qwen3"):
    """A real engine-based reasoning parser (think markers 200 / 201)."""
    from vllm.parser.engine import registered_adapters

    cls = {
        "qwen3": "Qwen3ParserReasoningAdapter",
    }[name]
    return getattr(registered_adapters, cls)(make_stub_tokenizer())


def engine_reasoner_cls(name: str = "qwen3"):
    return type(make_engine_reasoner(name))


def rows_of(bitmask) -> list[int]:
    """One number per bitmask row; fails if a row is not uniform."""
    out = []
    for row in bitmask:
        values = {int(v) for v in row}
        assert len(values) == 1, f"row is not uniform: {row}"
        out.append(values.pop())
    return out
