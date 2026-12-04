from mm.adapter import AgentRunner, TournamentAdapter, parse_observation
from mm.strategy import make_defended
from mm.types import Quotes


class FakeAdapter(TournamentAdapter):
    def __init__(self, feed): self.feed, self.sent = list(feed), []
    def poll(self): return self.feed.pop(0)
    def send_quotes(self, q): self.sent.append(q)


GOOD = {"ts": 1, "best_bid": 10_000, "best_ask": 10_002, "bid_size": 3, "ask_size": 3, "inventory": 0, "cash": 0}


def test_parse_rejects_garbage():
    bad = [None, {}, {**GOOD, "best_bid": 10_003}, {**GOOD, "best_bid": -1}, {**GOOD, "best_ask": "x"},
           {**GOOD, "inventory": None}, {k: v for k, v in GOOD.items() if k != "ts"}]
    assert all(parse_observation(b) is None for b in bad)
    assert parse_observation(GOOD) is not None


def test_bad_feed_pulls_quotes_and_recovers():
    a = FakeAdapter([GOOD, None, {**GOOD, "best_bid": 10_005}, {**GOOD, "ts": 4}])
    r = AgentRunner(a, make_defended())
    out = [r.step() for _ in range(4)]
    assert out[0].bid_px is not None
    assert out[1] == Quotes.none() and out[2] == Quotes.none()   # fail safe on bad data
    assert out[3].bid_px is not None and r.bad_ticks == 0        # recovers on good data
