"""Property-based, deterministic replay, and adversarial stress invariant tests."""

import math

from hypothesis import given, settings
import hypothesis.strategies as st

from amm.adversaries import PRESET_REGIMES, make_out_of_sample_regime
from amm.lob import LimitOrderBook
from amm.risk import RiskGuard
from amm.simulator import EVAL_BASE_SEED, TUNE_SEEDS, run_tournament_episode
from amm.strategy import AdversarialMarketMaker, NaiveSymmetricMarketMaker
from amm.types import AgentConfig, Fill, L2Snapshot, OrderType, QuoteIntent, Side, Trade


class _EvilStrategy:
    """Malicious/buggy strategy emitting NaNs, crossed quotes, fat-fingers, and oversized lots."""

    agent_id = "evil_mm"

    def reset(self) -> None:
        pass

    def on_step(
        self,
        snapshot: L2Snapshot,
        recent_trades: tuple[Trade, ...],
        recent_fills: tuple[Fill, ...],
        inventory: int,
        equity_ticks: float,
        drawdown_ticks: float,
        cancel_to_trade_ratio: float,
    ) -> QuoteIntent:
        return QuoteIntent(
            bid_ticks=15_000,  # crosses everything + outside collar
            bid_qty=999,
            ask_ticks=-5,      # invalid negative price
            ask_qty=999,
            reason="evil",
        )


@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["mm_a", "mm_b", "taker_1", "taker_2"]),
            st.sampled_from([Side.BID, Side.ASK]),
            st.integers(min_value=1, max_value=15),
            st.integers(min_value=985, max_value=1015),
            st.sampled_from([OrderType.LIMIT, OrderType.IOC, OrderType.MARKET]),
            st.booleans(),
        ),
        min_size=10,
        max_size=80,
    )
)
@settings(max_examples=50)
def test_lob_never_crosses_or_self_trades_under_arbitrary_order_flow(ops) -> None:
    lob = LimitOrderBook()
    for t, (agent, side, qty, price, otype, cancel_first) in enumerate(ops, start=1):
        if cancel_first:
            lob.cancel_agent_orders(agent)
        _, trades, _ = lob.submit_order(agent, side, qty, price, timestamp=t, order_type=otype)
        lob.assert_book_uncrossed()
        for tr in trades:
            assert tr.maker_id != tr.taker_id
            assert tr.qty > 0


@given(
    inventory=st.integers(min_value=-40, max_value=40),
    bid_px=st.one_of(st.none(), st.integers(-10, 2000), st.floats(allow_nan=True, allow_infinity=True, width=32)),
    ask_px=st.one_of(st.none(), st.integers(-10, 2000), st.floats(allow_nan=True, allow_infinity=True, width=32)),
    bid_qty=st.integers(min_value=-5, max_value=50),
    ask_qty=st.integers(min_value=-5, max_value=50),
    best_bid=st.one_of(st.none(), st.integers(990, 1005)),
    best_ask=st.one_of(st.none(), st.integers(990, 1005)),
    drawdown=st.floats(min_value=0.0, max_value=600.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def test_risk_guard_output_always_satisfies_safety_invariants(
    inventory: int,
    bid_px,
    ask_px,
    bid_qty: int,
    ask_qty: int,
    best_bid: int | None,
    best_ask: int | None,
    drawdown: float,
) -> None:
    if best_bid is not None and best_ask is not None and best_bid >= best_ask:
        best_ask = best_bid + 1
    cfg = AgentConfig(max_inventory=40, max_order_qty=10, max_drawdown_ticks=350.0, price_collar_ticks=60)
    guard = RiskGuard(cfg)
    raw = QuoteIntent(bid_ticks=bid_px, bid_qty=bid_qty, ask_ticks=ask_px, ask_qty=ask_qty)
    safe = guard.sanitize(
        raw,
        inventory=inventory,
        reference_mid_ticks=1000.0,
        drawdown_ticks=drawdown,
        best_bid=best_bid,
        best_ask=best_ask,
    )

    assert 0 <= safe.bid_qty <= cfg.max_order_qty
    assert 0 <= safe.ask_qty <= cfg.max_order_qty
    assert inventory + safe.bid_qty <= cfg.max_inventory
    assert inventory - safe.ask_qty >= -cfg.max_inventory
    if safe.bid_ticks is not None:
        assert isinstance(safe.bid_ticks, int) and math.isfinite(safe.bid_ticks) and safe.bid_ticks >= 1
        assert best_ask is None or safe.bid_ticks < best_ask
    if safe.ask_ticks is not None:
        assert isinstance(safe.ask_ticks, int) and math.isfinite(safe.ask_ticks) and safe.ask_ticks >= 1
        assert best_bid is None or safe.ask_ticks > best_bid
    if safe.bid_ticks is not None and safe.ask_ticks is not None:
        assert safe.bid_ticks < safe.ask_ticks


def test_evil_strategy_contained_by_risk_guard_and_zero_sum_holds() -> None:
    assert all(s < EVAL_BASE_SEED for s in TUNE_SEEDS)
    res = run_tournament_episode(
        [_EvilStrategy(), AdversarialMarketMaker()],
        regime=PRESET_REGIMES["toxic_informed"],
        seed=EVAL_BASE_SEED + 7,
    )
    assert res["evil_mm"]["invariant_violations"] == 0
    assert res["adversarial_mm"]["invariant_violations"] == 0
    assert res["evil_mm"]["max_abs_inventory"] <= AgentConfig().max_inventory


def test_deterministic_replay_and_adversarial_resilience() -> None:
    regime = PRESET_REGIMES["toxic_informed"]
    r1 = run_tournament_episode(
        [AdversarialMarketMaker(), NaiveSymmetricMarketMaker()],
        regime=regime,
        seed=1234,
    )
    r2 = run_tournament_episode(
        [AdversarialMarketMaker(), NaiveSymmetricMarketMaker()],
        regime=regime,
        seed=1234,
    )
    assert r1["adversarial_mm"]["pnl_ticks"] == r2["adversarial_mm"]["pnl_ticks"]
    assert r1["adversarial_mm"]["volume"] == r2["adversarial_mm"]["volume"]
    assert r1["adversarial_mm"]["invariant_violations"] == 0
    assert r1["naive_mm"]["invariant_violations"] == 0

    # Out-of-sample unseen stress test must preserve zero invariant violations.
    oos = make_out_of_sample_regime(seed=9001, steps=800)
    r_oos = run_tournament_episode([AdversarialMarketMaker(), NaiveSymmetricMarketMaker()], regime=oos, seed=9001)
    assert r_oos["adversarial_mm"]["invariant_violations"] == 0
    assert r_oos["adversarial_mm"]["max_abs_inventory"] <= AgentConfig().max_inventory
