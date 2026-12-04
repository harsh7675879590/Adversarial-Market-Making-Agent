"""Property-based, deterministic replay, and adversarial stress invariant tests."""

from hypothesis import given, settings
import hypothesis.strategies as st

from amm.adversaries import PRESET_REGIMES, make_out_of_sample_regime
from amm.lob import LimitOrderBook
from amm.risk import RiskGuard
from amm.simulator import run_tournament_episode
from amm.strategy import AdversarialMarketMaker, NaiveSymmetricMarketMaker
from amm.types import AgentConfig, OrderType, QuoteIntent, Side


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
    bid_px=st.integers(min_value=-10, max_value=2000),
    ask_px=st.integers(min_value=-10, max_value=2000),
    bid_qty=st.integers(min_value=-5, max_value=50),
    ask_qty=st.integers(min_value=-5, max_value=50),
    drawdown=st.floats(min_value=0.0, max_value=600.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80)
def test_risk_guard_output_always_satisfies_safety_invariants(
    inventory: int,
    bid_px: int,
    ask_px: int,
    bid_qty: int,
    ask_qty: int,
    drawdown: float,
) -> None:
    cfg = AgentConfig(max_inventory=40, max_order_qty=10, max_drawdown_ticks=350.0, price_collar_ticks=60)
    guard = RiskGuard(cfg)
    raw = QuoteIntent(bid_ticks=bid_px, bid_qty=bid_qty, ask_ticks=ask_px, ask_qty=ask_qty)
    safe = guard.sanitize(raw, inventory=inventory, reference_mid_ticks=1000.0, drawdown_ticks=drawdown)

    assert 0 <= safe.bid_qty <= cfg.max_order_qty
    assert 0 <= safe.ask_qty <= cfg.max_order_qty
    assert inventory + safe.bid_qty <= cfg.max_inventory
    assert inventory - safe.ask_qty >= -cfg.max_inventory
    if safe.bid_ticks is not None:
        assert safe.bid_ticks >= 1
    if safe.ask_ticks is not None:
        assert safe.ask_ticks >= 1
    if safe.bid_ticks is not None and safe.ask_ticks is not None:
        assert safe.bid_ticks < safe.ask_ticks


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
