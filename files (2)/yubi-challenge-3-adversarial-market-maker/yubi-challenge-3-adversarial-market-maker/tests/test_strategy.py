from mm.strategy import AvellanedaMM, FixedSpreadMM, MMConfig
from mm.types import Fill, Observation, Side


def obs(ts=0, bb=10_000, ba=10_002, bs=3, as_=3, inv=0, tape=(), mine=()):
    return Observation(ts, bb, ba, bs, as_, tuple(tape), tuple(mine), inv, 0)


def test_inventory_skew_direction():
    flat = AvellanedaMM(MMConfig()).quote(obs(inv=0))
    long = AvellanedaMM(MMConfig()).quote(obs(inv=15))
    short = AvellanedaMM(MMConfig()).quote(obs(inv=-15))
    assert long.bid_px <= flat.bid_px and long.ask_px <= flat.ask_px    # long -> quote lower, want to sell
    assert short.bid_px >= flat.bid_px and short.ask_px >= flat.ask_px  # short -> quote higher, want to buy


def test_quotes_never_self_crossed_and_have_positive_spread():
    s = AvellanedaMM(MMConfig())
    for i in range(50):
        q = s.quote(obs(ts=i, inv=(-1) ** i * i % 20))
        assert q.bid_px < q.ask_px


def _picked_off_fill(ts):  # a taker SELLS to us (we buy) at 10001
    return Fill(ts, 1, 2, "mm", "informed", Side.SELL, 10_001, 3)


def test_toxicity_widens_then_pulls_quotes():
    s = AvellanedaMM(MMConfig(markout_horizon=1))
    base = s.quote(obs(ts=0))
    widths, pulled = [], False
    for t in range(1, 40):
        # we keep buying while the market keeps falling away from us => negative markout
        q = s.quote(obs(ts=t, bb=10_000 - 3 * t, ba=10_002 - 3 * t, mine=[_picked_off_fill(t)]))
        if q.bid_px is None:
            pulled = True
            break
        widths.append(q.ask_px - q.bid_px)
    assert pulled, "agent never pulled quotes under sustained adverse selection"
    assert max(widths) > base.ask_px - base.bid_px, "spread did not widen before pulling"


def test_naive_variant_never_pulls():
    s = AvellanedaMM(MMConfig(defense=False, markout_horizon=1))
    for t in range(40):
        q = s.quote(obs(ts=t, bb=10_000 - 3 * t, ba=10_002 - 3 * t, mine=[_picked_off_fill(t)]))
        assert q.bid_px is not None


def test_empty_or_one_sided_book_is_handled():
    s = AvellanedaMM(MMConfig())
    assert s.quote(obs(bb=None, ba=None)).bid_px is None          # nothing known yet -> no quote
    s.quote(obs(ts=1))                                            # learn a fair value
    q = s.quote(obs(ts=2, bb=10_000, ba=None))                    # one-sided: quote on stale fair
    assert q.bid_px is not None
    q = s.quote(obs(ts=100, bb=None, ba=None))                    # stale beyond limit -> stop quoting
    assert q.bid_px is None and q.ask_px is None


def test_fixed_spread_baseline():
    q = FixedSpreadMM(2, 2).quote(obs())
    assert q.bid_px == 9_999 and q.ask_px == 10_003
