"""Tests for strict TournamentAdapter parsing and fail-safe AgentRunner behavior."""

from amm.adapter import AgentRunner, TournamentAdapter, parse_observation
from amm.strategy import AdversarialMarketMaker


class FakeAdapter(TournamentAdapter):
    def __init__(self, payloads: list[dict | None]) -> None:
        self._payloads = list(payloads)
        self.sent = []

    def poll(self):
        return self._payloads.pop(0) if self._payloads else None

    def send_quotes(self, quotes) -> None:
        self.sent.append(quotes)


GOOD = {
    "ts": 1,
    "best_bid": 10_000,
    "best_ask": 10_002,
    "bid_size": 4,
    "ask_size": 4,
    "inventory": 0,
    "cash": 0,
}


def test_parse_observation_rejects_malformed_crossed_and_stale() -> None:
    bad_payloads = [
        None,
        {},
        {**GOOD, "best_bid": 10_003},  # crossed
        {**GOOD, "best_bid": 10_002},  # locked
        {**GOOD, "best_bid": -5},      # negative price
        {**GOOD, "best_ask": "bad"},   # wrong type
        {**GOOD, "best_bid": True},    # bool masquerading as int
        {**GOOD, "inventory": None},
        {k: v for k, v in GOOD.items() if k != "ts"},
    ]
    assert all(parse_observation(p) is None for p in bad_payloads)
    assert parse_observation(GOOD) is not None
    # Stale timestamp (ts=1 when last_ts=5) must be rejected.
    assert parse_observation(GOOD, last_ts=5) is None


def test_agent_runner_pulls_quotes_on_bad_feed_and_recovers() -> None:
    feed = [
        GOOD,
        None,
        {**GOOD, "ts": 2, "best_bid": 10_005},  # crossed feed
        {**GOOD, "ts": 0},                      # stale regression
        {**GOOD, "ts": 4},                      # valid recovery
    ]
    adapter = FakeAdapter(feed)
    runner = AgentRunner(adapter, AdversarialMarketMaker())

    intents = [runner.step() for _ in range(4)]
    assert intents[0].bid_ticks is not None and intents[0].ask_ticks is not None
    assert intents[1].bid_ticks is None and intents[1].ask_ticks is None and intents[1].reason == "bad_or_stale_feed"
    assert intents[2].bid_ticks is None and intents[2].ask_ticks is None
    assert intents[3].bid_ticks is None and intents[3].ask_ticks is None
    assert runner.bad_ticks == 3

    # Step 5: valid recovery resets bad_ticks and resumes quoting safely.
    recovered = runner.step()
    assert recovered.bid_ticks is not None and recovered.ask_ticks is not None
    assert runner.bad_ticks == 0
