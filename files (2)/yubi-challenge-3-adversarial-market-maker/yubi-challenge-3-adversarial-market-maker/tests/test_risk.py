import math

from hypothesis import given, settings, strategies as st

from mm.risk import RiskGuard, RiskLimits
from mm.types import Quotes

px = st.one_of(st.none(), st.integers(-5, 20_000), st.floats(allow_nan=True, allow_infinity=True, width=32))
book = st.one_of(st.none(), st.integers(9_990, 10_010))


@settings(max_examples=500, deadline=None)
@given(px, st.integers(-100, 100), px, st.integers(-100, 100), st.integers(-60, 60), book, book)
def test_guard_always_outputs_safe_quotes(bp, bq, ap, aq, inv, bb, ba):
    L = RiskLimits(max_inv=20, max_order_qty=10)
    if bb is not None and ba is not None and bb >= ba:
        ba = bb + 1
    g = RiskGuard(L)
    inv = max(-20, min(20, inv))
    o = g.apply(Quotes(bp, bq, ap, aq), inv, bb, ba, equity=0.0)
    if o.bid_px is not None:
        assert math.isfinite(o.bid_px) and o.bid_px >= 1 and 0 < o.bid_qty <= 10
        assert inv + o.bid_qty <= 20                    # I1: cannot be filled past +cap
        assert ba is None or o.bid_px < ba              # I2: post-only
    if o.ask_px is not None:
        assert o.ask_px >= 1 and 0 < o.ask_qty <= 10
        assert inv - o.ask_qty >= -20                   # I1: cannot be filled past -cap
        assert bb is None or o.ask_px > bb
    if o.bid_px is not None and o.ask_px is not None:
        assert o.bid_px < o.ask_px                      # never self-crossed


def test_kill_switch_halts_permanently():
    g = RiskGuard(RiskLimits(max_drawdown=100))
    q = Quotes(100, 1, 102, 1)
    assert g.apply(q, 0, 99, 103, equity=0).bid_px is not None
    assert g.apply(q, 0, 99, 103, equity=-101) == Quotes.none()
    assert g.halted and g.apply(q, 0, 99, 103, equity=500) == Quotes.none()  # stays halted


def test_price_band_blocks_fat_finger():
    g = RiskGuard(RiskLimits(price_band=10))
    o = g.apply(Quotes(5_000, 1, 10_001, 1), 0, 9_999, 10_001, 0.0)
    assert o.bid_px is None and o.ask_px is not None


def test_at_cap_only_reducing_side_quotes():
    g = RiskGuard(RiskLimits(max_inv=5))
    o = g.apply(Quotes(100, 3, 102, 3), 5, 99, 103, 0.0)
    assert o.bid_px is None and o.ask_px is not None
