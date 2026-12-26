"""When the gateway restarts itself after the proxy keeps refusing its calls (space/throttle.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
from throttle import Throttle, is_throttled  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class TooManyRequestsError(Exception):
    pass


def test_recognises_the_proxy_refusal():
    assert is_throttled(TooManyRequestsError("Too many requests to the API, please try again later."))
    assert is_throttled(Exception("Client error '429 Too Many Requests' for url 'https://x.hf.space/queue/join'"))
    assert not is_throttled(TimeoutError("GPU worker sent no answer in 120s"))
    assert not is_throttled(Exception("You have exceeded your GPU quota"))


def test_restarts_once_after_refusals_go_on():
    clock = Clock()
    th = Throttle(after=600, min_uptime=1800, clock=clock)
    clock.t = 2000
    assert not th.hit()
    clock.t = 2500
    assert not th.hit()
    clock.t = 2600
    assert th.hit()
    clock.t = 3500
    assert not th.hit()   # at most once per process


def test_a_call_that_goes_through_starts_the_count_again():
    clock = Clock()
    th = Throttle(after=600, min_uptime=0, clock=clock)
    assert not th.hit()
    clock.t = 500
    th.ok()
    clock.t = 700
    assert not th.hit()
    clock.t = 1300
    assert th.hit()


def test_a_fresh_container_waits_before_restarting_again():
    clock = Clock()
    th = Throttle(after=600, min_uptime=1800, clock=clock)
    assert not th.hit()
    clock.t = 1000
    assert not th.hit()   # refused for 1000 s, but up for less than 30 min
    clock.t = 1800
    assert th.hit()


def test_defaults_restart_a_container_refused_from_the_start_within_about_ten_minutes():
    clock = Clock()
    th = Throttle(clock=clock)
    assert not th.hit()
    clock.t = 300
    assert not th.hit()   # refused for 5 minutes, but up for less than 10
    clock.t = 600
    assert th.hit()
