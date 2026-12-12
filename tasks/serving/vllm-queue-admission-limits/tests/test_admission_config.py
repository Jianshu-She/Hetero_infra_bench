"""The two limits as configuration fields and as command-line options."""

import argparse
import dataclasses

import pytest
from pydantic import ValidationError

from _helpers import make_scheduler_config
from vllm.config.scheduler import SchedulerConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

FIELDS = ["max_num_queued_reqs", "max_num_queued_tokens"]


def _parse(*argv: str) -> argparse.Namespace:
    """Parse an engine command line. EngineArgs itself is not instantiated,
    because that looks the default model up on the Hugging Face hub."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    try:
        return parser.parse_args(list(argv))
    except SystemExit as e:
        pytest.fail(f"command line {argv} was not accepted (exit {e.code})")


# -- existing behaviour -----------------------------------------------------


def test_existing_scheduler_options_still_parse():
    args = _parse("--max-num-seqs", "17", "--max-num-batched-tokens", "2k")
    assert args.max_num_seqs == 17
    assert args.max_num_batched_tokens == 2000


def test_scheduler_config_without_limits_still_builds():
    config = make_scheduler_config()
    assert config.max_num_seqs >= 1


# -- new fields -------------------------------------------------------------


@pytest.mark.parametrize("field", FIELDS)
def test_scheduler_config_default_is_no_limit(field):
    config = make_scheduler_config()
    assert hasattr(config, field), f"SchedulerConfig has no field {field}"
    assert getattr(config, field) is None


def test_scheduler_config_keeps_given_values():
    config = make_scheduler_config(max_num_queued_reqs=100, max_num_queued_tokens=32000)
    assert config.max_num_queued_reqs == 100
    assert config.max_num_queued_tokens == 32000


@pytest.mark.parametrize("field", FIELDS)
def test_scheduler_config_accepts_zero(field):
    assert getattr(make_scheduler_config(**{field: 0}), field) == 0


@pytest.mark.parametrize("field", FIELDS)
def test_scheduler_config_rejects_negative(field):
    assert field in SchedulerConfig.__dataclass_fields__, (
        f"SchedulerConfig has no field {field}"
    )
    with pytest.raises(ValidationError):
        SchedulerConfig(
            runner_type="generate",
            max_model_len=4096,
            is_encoder_decoder=False,
            **{field: -1},
        )


# -- command line -----------------------------------------------------------


def test_cli_default_is_no_limit():
    args = _parse()
    for field in FIELDS:
        assert hasattr(args, field), f"no command-line option for {field}"
        assert getattr(args, field) is None


@pytest.mark.parametrize("field", FIELDS)
def test_engine_args_has_the_field(field):
    defaults = {f.name: f.default for f in dataclasses.fields(EngineArgs)}
    assert field in defaults, f"EngineArgs has no field {field}"
    assert defaults[field] is None


def test_cli_plain_numbers():
    args = _parse("--max-num-queued-reqs", "64", "--max-num-queued-tokens", "4096")
    assert args.max_num_queued_reqs == 64
    assert args.max_num_queued_tokens == 4096


@pytest.mark.parametrize(
    "text, value", [("32k", 32_000), ("1K", 1_024), ("2m", 2_000_000), ("0", 0)]
)
def test_cli_token_limit_accepts_short_notation(text, value):
    """Same notation as the existing --max-num-batched-tokens option."""
    args = _parse("--max-num-queued-tokens", text)
    assert args.max_num_queued_tokens == value
    assert args.max_num_queued_reqs is None
