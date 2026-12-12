"""Hidden check: a request that has to wait for encoder cache space must not be
overtaken for ever by later image requests.

Everything goes through the scheduler's public calls: add_request(),
schedule(), update_from_output(). The assertions are about what gets
scheduled and when, never about how the scheduler decides it.
"""

import pytest
from sched_helpers import (
    create_request,
    create_scheduler,
    finish_step,
    install_offline_budget,
)

# How many scheduling steps a waiting request may take before the check calls
# it starved. A correct scheduler needs 1 to 3 in these scenarios; the
# unfixed scheduler never schedules it (checked up to 200 steps).
DEADLINE_STEPS = 8


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    install_offline_budget(monkeypatch)


class Traffic:
    """Drives a scheduler the way the engine does.

    overlapping=True: the next step is scheduled before the previous one has
    finished (two steps in flight), as with asynchronous scheduling.
    overlapping=False: each step finishes before the next one is scheduled.
    """

    def __init__(self, scheduler, overlapping, encoder_budget, token_budget=1024):
        self.scheduler = scheduler
        self.overlapping = overlapping
        self.encoder_budget = encoder_budget
        self.token_budget = token_budget
        self.in_flight = []
        self.requests = {}
        self.scheduled_tokens = {}
        self.num_small = 0

    def add(self, request):
        self.requests[request.request_id] = request
        self.scheduler.add_request(request)
        return request

    def add_small(self, num_tokens=300, offset=10, length=250):
        self.num_small += 1
        name = f"small{self.num_small}"
        return self.add(create_request(name, num_tokens, [(offset, length, name)]))

    def step(self):
        """Schedule one step and return its output."""
        if not self.overlapping and self.in_flight:
            self._finish_oldest()
        output = self.scheduler.schedule()
        self.in_flight.append((output, self.check(output)))
        if self.overlapping and len(self.in_flight) > 1:
            self._finish_oldest()
        return output

    def finish_all(self):
        while self.in_flight:
            self._finish_oldest()

    def _finish_oldest(self):
        output, still_prefilling = self.in_flight.pop(0)
        finish_step(self.scheduler, output, still_prefilling)

    def check(self, output):
        """Check one step's output and return the requests whose prompt is
        not yet fully scheduled after it."""
        # Limits that hold for every step, whatever the scheduling order.
        assert sum(output.num_scheduled_tokens.values()) <= self.token_budget
        encoder_tokens = 0
        for req_id, input_ids in output.scheduled_encoder_inputs.items():
            assert req_id in output.num_scheduled_tokens
            features = self.requests[req_id].mm_features
            encoder_tokens += sum(features[i].mm_position.length for i in input_ids)
        assert encoder_tokens <= self.encoder_budget, (
            f"one step was given {encoder_tokens} encoder tokens, "
            f"the limit is {self.encoder_budget}"
        )
        for req_id, num_tokens in output.num_scheduled_tokens.items():
            assert num_tokens > 0
            total = self.scheduled_tokens.get(req_id, 0) + num_tokens
            self.scheduled_tokens[req_id] = total
            # every request here stops after one output token
            assert total <= self.requests[req_id].num_prompt_tokens
        return {
            req_id
            for req_id in output.num_scheduled_tokens
            if self.scheduled_tokens[req_id] < self.requests[req_id].num_prompt_tokens
        }


def _run_until_scheduled(traffic, waiting, arrivals_per_step, max_steps, **small):
    """Keep image requests arriving; return (step, output) of the step that
    schedules `waiting`, or (None, None)."""
    for step in range(1, max_steps + 1):
        for _ in range(arrivals_per_step):
            traffic.add_small(**small)
        output = traffic.step()
        if waiting.request_id in output.num_scheduled_tokens:
            return step, output
    return None, None


def _drain(traffic, max_steps=60):
    """No more arrivals: every request that was added must get scheduled in
    full."""
    for _ in range(max_steps):
        traffic.step()
        if not traffic.scheduler.has_requests():
            break
    traffic.finish_all()
    missing = {
        req_id: (traffic.scheduled_tokens.get(req_id, 0), r.num_prompt_tokens)
        for req_id, r in traffic.requests.items()
        if traffic.scheduled_tokens.get(req_id, 0) != r.num_prompt_tokens
    }
    assert not missing, f"not fully scheduled (got, wanted): {missing}"


FOUR_IMAGES = [(10, 250), (260, 250), (510, 250), (760, 250)]
ONE_IMAGE_AT_START = [(0, 800)]
ONE_IMAGE_LATER = [(150, 700)]
TWO_IMAGES = [(20, 400), (500, 450)]


def _big(images, num_tokens=1020):
    return create_request(
        "big", num_tokens, [(o, n, f"big{i}") for i, (o, n) in enumerate(images)]
    )


@pytest.mark.parametrize(
    "big_images",
    [FOUR_IMAGES, ONE_IMAGE_AT_START, ONE_IMAGE_LATER, TWO_IMAGES],
    ids=["four-images", "one-image-at-start", "one-image-later", "two-images"],
)
@pytest.mark.parametrize("arrivals_per_step", [2, 3, 5])
def test_waiting_request_is_scheduled_while_image_requests_keep_arriving(
    big_images, arrivals_per_step
):
    """Chunked prefill off, steps overlap. Three one-image requests are in
    flight when a request arrives whose images need most of the encoder cache.
    One-image requests keep arriving at every step. The big request must be
    scheduled, whole, within DEADLINE_STEPS steps."""
    scheduler = create_scheduler(overlapping_steps=True)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    for _ in range(3):
        traffic.add_small()
    first = traffic.step()
    assert first.num_scheduled_tokens == {"small1": 300, "small2": 300, "small3": 300}

    big = traffic.add(_big(big_images))
    step, output = _run_until_scheduled(
        traffic, big, arrivals_per_step, DEADLINE_STEPS
    )
    assert step is not None, (
        f"'big' was not scheduled in {DEADLINE_STEPS} steps while later image "
        "requests kept being scheduled"
    )
    # Chunked prefill is off: the whole prompt in one step, with all its images.
    assert output.num_scheduled_tokens["big"] == 1020
    assert sorted(output.scheduled_encoder_inputs["big"]) == list(
        range(len(big_images))
    )
    # The later requests are not lost either.
    _drain(traffic)


@pytest.mark.parametrize(
    "small",
    [
        dict(num_tokens=200, offset=0, length=150),
        dict(num_tokens=500, offset=40, length=420),
        dict(num_tokens=120, offset=5, length=100),
    ],
    ids=["150-token-images", "420-token-images", "100-token-images"],
)
def test_waiting_request_is_scheduled_with_other_image_sizes(small):
    """Same situation with other sizes for the requests that keep arriving."""
    scheduler = create_scheduler(overlapping_steps=True)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    for _ in range(2):
        traffic.add_small(**small)
    first = traffic.step()
    assert set(first.num_scheduled_tokens) == {"small1", "small2"}

    big = traffic.add(_big([(30, 480), (520, 480)], num_tokens=1010))
    step, output = _run_until_scheduled(traffic, big, 4, DEADLINE_STEPS, **small)
    assert step is not None, f"'big' was not scheduled in {DEADLINE_STEPS} steps"
    assert output.num_scheduled_tokens["big"] == 1010
    assert sorted(output.scheduled_encoder_inputs["big"]) == [0, 1]
    _drain(traffic)


def test_waiting_request_is_scheduled_with_configured_encoder_cache_size():
    """Same situation with an encoder cache size set by the user (600 tokens).
    The waiting request needs all of it (two images of 300)."""
    scheduler = create_scheduler(overlapping_steps=True, encoder_cache_size=600)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    traffic.add(create_request("busy", 400, [(0, 300, "busy")]))
    assert traffic.step().num_scheduled_tokens == {"busy": 400}

    waiting = traffic.add(
        create_request("waiting", 1000, [(10, 300, "w0"), (500, 300, "w1")])
    )
    step, output = _run_until_scheduled(
        traffic, waiting, 2, DEADLINE_STEPS, num_tokens=300, offset=10, length=100
    )
    assert step is not None, f"'waiting' was not scheduled in {DEADLINE_STEPS} steps"
    assert output.num_scheduled_tokens["waiting"] == 1000
    assert sorted(output.scheduled_encoder_inputs["waiting"]) == [0, 1]
    _drain(traffic)


def test_two_waiting_requests_are_both_scheduled():
    """Two big requests wait one behind the other; both get their turn."""
    scheduler = create_scheduler(overlapping_steps=True)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    for _ in range(3):
        traffic.add_small()
    traffic.step()
    big_a = traffic.add(create_request("big_a", 1000, [(10, 900, "a")]))
    big_b = traffic.add(create_request("big_b", 1000, [(50, 850, "b")]))
    seen = {}
    for step in range(1, 2 * DEADLINE_STEPS + 1):
        traffic.add_small()
        traffic.add_small()
        output = traffic.step()
        for name in ("big_a", "big_b"):
            if name in output.num_scheduled_tokens:
                assert output.num_scheduled_tokens[name] == 1000
                seen[name] = step
        if len(seen) == 2:
            break
    assert set(seen) == {"big_a", "big_b"}, f"scheduled: {seen}"
    assert big_a.request_id in seen and big_b.request_id in seen
    _drain(traffic)


# ---- behaviour that must stay as it is ------------------------------------


def test_text_requests_are_not_held_behind_a_waiting_request():
    """A request without images that arrives after the waiting request is
    scheduled in the next step; the waiting request is scheduled whole no
    later than the step after the in-flight work has finished."""
    scheduler = create_scheduler(overlapping_steps=True)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    traffic.add(create_request("in_flight", 800, [(0, 600, "busy")]))
    assert traffic.step().num_scheduled_tokens == {"in_flight": 800}

    traffic.add(create_request("waiting", 800, [(100, 600, "new")]))
    traffic.add(create_request("text", 100))
    traffic.add(create_request("small_mm", 300, [(10, 200, "small")]))
    second = traffic.step()  # in_flight's step is finished right after this
    assert second.num_scheduled_tokens.get("text") == 100

    scheduled = dict(second.num_scheduled_tokens)
    if "waiting" not in scheduled:
        scheduled.update(traffic.step().num_scheduled_tokens)
    assert scheduled.get("waiting") == 800
    _drain(traffic)


@pytest.mark.parametrize("num_text", [1, 4])
def test_text_requests_keep_flowing_while_a_request_waits(num_text):
    """While an earlier step that holds most of the encoder cache is still in
    flight, text-only requests that arrive behind a waiting image request are
    scheduled in the step after they arrive, round after round."""
    scheduler = create_scheduler(overlapping_steps=True)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    traffic.add(create_request("holder", 700, [(0, 650, "holder")]))
    first = scheduler.schedule()  # kept in flight by hand until the end
    traffic.check(first)
    assert first.num_scheduled_tokens == {"holder": 700}
    traffic.add(create_request("waiting", 600, [(50, 500, "w")]))

    scheduled = {}
    for round_ in range(4):
        names = [f"text{round_}_{i}" for i in range(num_text)]
        for name in names:
            traffic.add(create_request(name, 60))
        output = scheduler.schedule()
        traffic.check(output)
        assert {n: output.num_scheduled_tokens.get(n) for n in names} == dict.fromkeys(
            names, 60
        )
        scheduled.update(output.num_scheduled_tokens)
        finish_step(scheduler, output)

    finish_step(scheduler, first)
    output = scheduler.schedule()
    traffic.check(output)
    scheduled.update(output.num_scheduled_tokens)
    assert scheduled.get("waiting") == 600


def test_request_that_can_never_fit_does_not_block_later_requests():
    """Encoder cache of 600 tokens; a request whose two images need 800
    together can never be scheduled with chunked prefill off. Later image
    requests must still be served, however long that request stays queued."""
    scheduler = create_scheduler(overlapping_steps=True, encoder_cache_size=600)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    traffic.add(create_request("busy", 400, [(0, 300, "busy")]))
    assert traffic.step().num_scheduled_tokens == {"busy": 400}

    traffic.add(create_request("too_big", 1000, [(10, 400, "t0"), (500, 400, "t1")]))
    served = {}
    for step in range(1, 13):
        small = traffic.add_small(num_tokens=300, offset=10, length=100)
        for _ in range(3):
            output = traffic.step()
            if small.request_id in output.num_scheduled_tokens:
                served[small.request_id] = output.num_scheduled_tokens[
                    small.request_id
                ]
                break
        assert served.get(small.request_id) == 300, (
            f"{small.request_id} was not scheduled within 3 steps behind a "
            "request that can never fit the encoder cache"
        )
    assert len(served) == 12


def test_no_overlap_waiting_request_is_scheduled_at_once():
    """Steps do not overlap: the big request is scheduled in the first step
    after it arrives (this already works and must keep working)."""
    scheduler = create_scheduler(overlapping_steps=False)
    traffic = Traffic(scheduler, overlapping=False, encoder_budget=1024)
    for _ in range(3):
        traffic.add_small()
    traffic.step()
    big = traffic.add(_big(FOUR_IMAGES))
    step, output = _run_until_scheduled(traffic, big, 2, DEADLINE_STEPS)
    assert step == 1
    assert output.num_scheduled_tokens["big"] == 1020
    _drain(traffic)


def test_chunked_prefill_on_big_request_starts_at_once_and_completes():
    """Chunked prefill on (the default): the big request may be scheduled in
    pieces and starts in the first step after it arrives (already works)."""
    scheduler = create_scheduler(overlapping_steps=True, enable_chunked_prefill=True)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    for _ in range(3):
        traffic.add_small()
    traffic.step()
    big = traffic.add(_big(FOUR_IMAGES))
    step, output = _run_until_scheduled(traffic, big, 2, DEADLINE_STEPS)
    assert step == 1
    assert 0 < output.num_scheduled_tokens["big"] <= 1020
    _drain(traffic)
    assert traffic.scheduled_tokens["big"] == 1020


def test_encoder_cache_limit_within_one_step_is_kept():
    """Requests that arrive together and do not fit the encoder cache together
    are not put in the same step, and a prompt is never cut in front of its
    image when chunked prefill is off."""
    scheduler = create_scheduler(overlapping_steps=True, encoder_cache_size=700)
    traffic = Traffic(scheduler, overlapping=True, encoder_budget=1024)
    traffic.add(create_request("first", 400, [(100, 300, "f")]))
    traffic.add(create_request("second", 600, [(100, 450, "s")]))
    assert traffic.step().num_scheduled_tokens == {"first": 400}
    scheduled = {}
    for _ in range(3):
        scheduled.update(traffic.step().num_scheduled_tokens)
    assert scheduled == {"second": 600}
