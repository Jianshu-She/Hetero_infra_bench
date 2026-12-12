# Finding the end of reasoning costs more the longer a request has been running

## Where this happens

The repository is vLLM, checked out in `vllm/`. The code is the engine's
structured-output manager, `StructuredOutputManager` in
`vllm/v1/structured_output/__init__.py`, and the reasoning parsers it asks.

Some words used below:

- **Structured output**: the user asks for output that follows a grammar (for
  example a JSON schema). At every step the manager produces a **bitmask**
  row that tells the sampler which tokens the grammar allows next.
- **Reasoning phase**: with a reasoning model, the output starts with free
  "thinking" text that the grammar must not constrain. The grammar only
  applies after the **end-of-reasoning marker** (for Qwen3 the single token
  `</think>`). A **reasoning parser** knows what the marker looks like.
- **Engine-based parser**: the newer family of reasoning parsers, subclasses
  of `ParserEngineReasoningAdapter` (`vllm/parser/engine/adapters.py`, the
  concrete classes are in `vllm/parser/engine/registered_adapters.py`). The
  older family ("legacy parsers" below) are the other subclasses of
  `ReasoningParser` in `vllm/reasoning/`.
- **Draft tokens**: with speculative decoding, a cheap predictor proposes a
  few next tokens per step and the model then accepts a prefix of them. The
  manager gets the proposed tokens for a step as a list; positions whose
  draft was rejected are filled with `-1` at the end of the list.
- **Token history**: `request.all_token_ids`, the prompt plus everything
  generated so far for that request.

## The problem

While a request is still in its reasoning phase, the manager has to notice
the step in which reasoning ends. It does this in three places:

1. `grammar_bitmask(...)`, for the draft tokens of the step (reasoning may end
   in the middle of the drafts; the rows after the marker must then be
   constrained);
2. `should_advance(request, new_token_ids=...)`, for the tokens accepted in
   the step;
3. `should_advance(request)` without `new_token_ids`, used when new draft
   tokens are validated; here the step's tokens are the tail of the history
   starting at `request.num_computed_tokens - request.num_output_placeholders`.

With an engine-based parser, each of these reads the request's whole token
history again, in every step, and in `grammar_bitmask` the work is repeated
for every draft token. So the cost of one step grows with the number of
tokens the request has already produced, and a long reasoning phase gets
slower and slower. Measured on the starting code with the Qwen3 parser
(number of history elements read by one call):

| tokens in the history | `should_advance` with 3 new tokens | `grammar_bitmask` with 4 drafts |
|---|---|---|
| 40 | 43 to 86 | 40 |
| 200 000 | 200 000 to 400 000 | 200 000 |

## What is required

For engine-based parsers whose end-of-reasoning marker is a single token of
the vocabulary, make the cost of each of the three calls depend only on the
number of tokens of the current step (the draft tokens, or the new tokens),
not on the length of the history, **without changing what the manager
decides**.

1. **Cost.** In one call, for one request, the number of elements read from
   `request.all_token_ids` must be at most `4 * w + 8`, where `w` is the
   number of draft tokens (case 1), of new tokens (case 2) or of tokens in
   the window (case 3). Asking for the length (`len(...)`) is free. This must
   hold on every call, including the first call the manager ever sees for a
   request whose history is already long: you may rely on the fact that, as
   long as `reasoning_ended` is false, reasoning did not end anywhere before
   the current step's tokens.

2. **Same results.** Everything the starting code decides stays as it is:
   - the return value of `should_advance`, and what it records on
     `request.structured_output_request`: `reasoning_ended` and
     `reasoning_end_token_index` (the position in the history of the marker,
     that is, of the last reasoning token);
   - `trim_reasoning_for_advance` keeps returning the tokens after the marker;
   - the bitmask returned by `grammar_bitmask`: one row per draft token plus
     the extra row, unconstrained rows up to and including the marker's row,
     constrained rows after it, the handling of `-1` padding and of drafts
     the grammar rejects after the marker; the grammar is rolled back to the
     state it had before the call, and `grammar_bitmask` records nothing on
     the request.

3. **Legacy parsers keep working exactly as now.** They are still asked
   through `is_reasoning_end_streaming(input_ids, delta_ids)` with the
   sequence so far and the new tokens. Two properties of the starting code
   must stay:
   - among draft tokens they are asked one token at a time (some of them
     answer by the newest marker in `delta_ids`, and would give a different
     answer for several tokens at once);
   - in `should_advance`, when such a parser reports the end for the step's
     tokens as a whole but for no single token, the last index of the history
     is recorded as `reasoning_end_token_index`.

   There is no cost requirement for legacy parsers.

4. Requests that are past their reasoning phase, requests without a reasoning
   parser, and `enable_in_reasoning` behave as before. The parsers' existing
   public methods (for example `is_reasoning_end`) keep their meaning.

## What the check uses

The check is automatic and hidden. It does not measure time. It calls the
three entry points above with requests whose `all_token_ids` is an object
that counts how many of its elements are read, and compares the manager's
decisions with the expected ones.

- The history is a read-only `collections.abc.Sequence` of ints (it supports
  `len`, indexing, slicing, iteration); do not assume it is a `list` or a
  particular vLLM class. Every element obtained from it counts as one read,
  by whatever route (index, slice, iteration, `in`, `list(...)`).
- The request objects in the check have only these attributes: `request_id`,
  `use_structured_output`, `prompt_token_ids`, `all_token_ids`,
  `num_computed_tokens`, `num_output_placeholders`, and
  `structured_output_request` with `grammar`, `reasoner`, `reasoning_ended`,
  `reasoning_end_token_index`, `reasoning_parser_kwargs`.
- The engine-based parser in the check is the repository's Qwen3 reasoning
  adapter, built the way the repository's own parser tests build it: from a
  stub tokenizer whose `get_vocab()` returns the marker tokens (see
  `make_mock_tokenizer` in `tests/parser/engine/conftest.py`). The step's
  tokens in the cost checks are ordinary tokens and at most one `</think>`.
- The grammar is a small stand-in with the methods of
  `StructuredOutputGrammar`; the bitmask comes from the backend's
  `allocate_token_bitmask`.
- Keep the signatures of `grammar_bitmask`, `should_advance`,
  `should_fill_bitmask` and `trim_reasoning_for_advance`.

No GPU, no model and no download are needed to work on this. The existing
tests in `tests/v1/structured_output/test_reasoning_structured_output.py` show
how to build a manager on a CPU without a tokenizer.
