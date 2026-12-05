"""Core domain types using integer tick and lot arithmetic to prevent float drift."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Protocol


class Side(str, Enum):
    """Order side in the limit order book."""

    BID = "BID"
    ASK = "ASK"

    @property
    def sign(self) -> int:
        """Signed direction (+1 for BID/buy, -1 for ASK/sell)."""
        return 1 if self is Side.BID else -1

    @property
    def opposite(self) -> Side:
        """Return the opposing side of the book."""
        return Side.ASK if self is Side.BID else Side.BID


class OrderType(str, Enum):
    """Supported execution instructions."""

    LIMIT = "LIMIT"
    IOC = "IOC"
    MARKET = "MARKET"


@dataclass(frozen=True, slots=True)
class Order:
    """Resting or incoming order represented in discrete price ticks and lot quantities."""

    order_id: int
    agent_id: str
    side: Side
    price_ticks: int
    qty: int
    timestamp: int
    order_type: OrderType = OrderType.LIMIT

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("Order agent_id must be non-empty")
        if isinstance(self.qty, bool) or not isinstance(self.qty, int) or self.qty <= 0:
            raise ValueError(f"Order qty must be a positive int, got {self.qty!r}")
        if self.order_type is not OrderType.MARKET and (
            isinstance(self.price_ticks, bool)
            or not isinstance(self.price_ticks, int)
            or self.price_ticks <= 0
        ):
            raise ValueError(f"Non-market order price_ticks must be a positive int, got {self.price_ticks!r}")


@dataclass(frozen=True, slots=True)
class Trade:
    """Executed match between an aggressive incoming order and a resting passive order."""

    trade_id: int
    timestamp: int
    price_ticks: int
    qty: int
    aggressor_side: Side
    maker_id: str
    taker_id: str
    maker_order_id: int
    taker_order_id: int


@dataclass(frozen=True, slots=True)
class Fill:
    """Agent-centric execution record with signed cashflow and fee accounting."""

    timestamp: int
    order_id: int
    side: Side
    price_ticks: int
    qty: int
    is_maker: bool
    fee_ticks: float


@dataclass(frozen=True, slots=True)
class L2Level:
    """Aggregated depth at a single discrete price level."""

    price_ticks: int
    qty: int
    order_count: int


@dataclass(frozen=True, slots=True)
class L2Snapshot:
    """Observable market state visible to agents (no latent oracle state)."""

    timestamp: int
    bids: tuple[L2Level, ...]
    asks: tuple[L2Level, ...]
    last_trade_ticks: int | None
    tick_size: float
    lot_size: float

    @property
    def best_bid(self) -> int | None:
        return self.bids[0].price_ticks if self.bids else None

    @property
    def best_ask(self) -> int | None:
        return self.asks[0].price_ticks if self.asks else None

    @property
    def best_bid_qty(self) -> int:
        return self.bids[0].qty if self.bids else 0

    @property
    def best_ask_qty(self) -> int:
        return self.asks[0].qty if self.asks else 0

    @property
    def mid_ticks(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return 0.5 * (self.best_bid + self.best_ask)
        if self.best_bid is not None:
            return float(self.best_bid)
        if self.best_ask is not None:
            return float(self.best_ask)
        return float(self.last_trade_ticks) if self.last_trade_ticks is not None else None

    @property
    def spread_ticks(self) -> int | None:
        if self.best_bid is not None and self.best_ask is not None:
            return self.best_ask - self.best_bid
        return None

    @property
    def microprice_ticks(self) -> float | None:
        """Volume-imbalance weighted touch price when both sides are populated."""
        if self.best_bid is None or self.best_ask is None:
            return self.mid_ticks
        bq = self.best_bid_qty
        aq = self.best_ask_qty
        denom = bq + aq
        if denom <= 0:
            return 0.5 * (self.best_bid + self.best_ask)
        return (self.best_bid * aq + self.best_ask * bq) / denom


@dataclass(frozen=True, slots=True)
class QuoteIntent:
    """Desired two-sided (or one-sided / pulled) passive quote from a market maker."""

    bid_ticks: int | None
    bid_qty: int
    ask_ticks: int | None
    ask_qty: int
    cancel_existing: bool = True
    reason: str = "normal"
    telemetry: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MarketConfig:
    """Exchange microstructure parameters."""

    tick_size: float = 0.01
    lot_size: float = 1.0
    maker_fee_bps: float = -0.5  # -0.5 bps maker rebate (0.005%)
    taker_fee_bps: float = 2.0   # +2.0 bps taker fee
    initial_mid_ticks: int = 10_000  # $100.00
    l2_depth: int = 5
    stp_enabled: bool = True  # Self-trade prevention

    def __post_init__(self) -> None:
        if not math.isfinite(self.tick_size) or self.tick_size <= 0:
            raise ValueError(f"tick_size must be finite and > 0, got {self.tick_size}")
        if not math.isfinite(self.lot_size) or self.lot_size <= 0:
            raise ValueError(f"lot_size must be finite and > 0, got {self.lot_size}")
        if not math.isfinite(self.maker_fee_bps) or not math.isfinite(self.taker_fee_bps):
            raise ValueError("maker_fee_bps and taker_fee_bps must be finite")
        if self.initial_mid_ticks <= 0:
            raise ValueError(f"initial_mid_ticks must be > 0, got {self.initial_mid_ticks}")
        if self.l2_depth <= 0:
            raise ValueError(f"l2_depth must be > 0, got {self.l2_depth}")


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Risk and quantitative parameters for the Adversarial Market-Making Agent."""

    agent_id: str = "adversarial_mm"
    max_inventory: int = 40
    base_order_qty: int = 4
    max_order_qty: int = 10
    gamma_base: float = 0.06
    inventory_risk_accel: float = 2.5
    kappa_default: float = 1.6
    horizon_steps: float = 12.0
    min_half_spread_ticks: float = 1.5
    max_half_spread_ticks: float = 28.0
    vol_ewma_alpha: float = 0.12
    ofi_ewma_alpha: float = 0.25
    vpin_bucket_volume: int = 30
    vpin_window_buckets: int = 12
    vpin_defensive_threshold: float = 0.58
    vpin_halt_threshold: float = 0.82
    toxicity_spread_coeff: float = 14.0
    asymmetry_coeff: float = 1.65
    markout_horizon: int = 4
    markout_ewma_alpha: float = 0.20
    spoof_cancel_ratio_threshold: float = 4.5
    max_drawdown_ticks: float = 350.0
    price_collar_ticks: int = 60

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("agent_id must be non-empty")
        float_fields = (
            self.gamma_base,
            self.inventory_risk_accel,
            self.kappa_default,
            self.horizon_steps,
            self.min_half_spread_ticks,
            self.max_half_spread_ticks,
            self.vol_ewma_alpha,
            self.ofi_ewma_alpha,
            self.vpin_defensive_threshold,
            self.vpin_halt_threshold,
            self.toxicity_spread_coeff,
            self.asymmetry_coeff,
            self.markout_ewma_alpha,
            self.spoof_cancel_ratio_threshold,
            self.max_drawdown_ticks,
        )
        if not all(math.isfinite(val) for val in float_fields):
            raise ValueError("All floating-point AgentConfig parameters must be finite")
        if self.max_inventory <= 0:
            raise ValueError(f"max_inventory must be > 0, got {self.max_inventory}")
        if self.base_order_qty <= 0 or self.max_order_qty < self.base_order_qty:
            raise ValueError("base_order_qty must be > 0 and <= max_order_qty")
        if self.gamma_base <= 0 or self.kappa_default <= 0 or self.horizon_steps <= 0:
            raise ValueError("gamma_base, kappa_default, and horizon_steps must be > 0")
        if self.inventory_risk_accel < 0 or self.toxicity_spread_coeff < 0 or self.asymmetry_coeff < 0:
            raise ValueError("Risk/toxicity multipliers must be >= 0")
        if self.spoof_cancel_ratio_threshold < 0 or self.markout_horizon < 1:
            raise ValueError("Invalid spoof threshold or markout_horizon")
        if not (
            0.0 < self.vol_ewma_alpha <= 1.0
            and 0.0 < self.ofi_ewma_alpha <= 1.0
            and 0.0 < self.markout_ewma_alpha <= 1.0
        ):
            raise ValueError("EWMA alphas must be in (0, 1]")
        if self.min_half_spread_ticks < 0 or self.max_half_spread_ticks < self.min_half_spread_ticks:
            raise ValueError("Invalid half-spread bounds")
        if self.vpin_bucket_volume <= 0 or self.vpin_window_buckets <= 0:
            raise ValueError("vpin_bucket_volume and vpin_window_buckets must be > 0")
        if not (0.0 < self.vpin_defensive_threshold < self.vpin_halt_threshold <= 1.0):
            raise ValueError("Must satisfy 0 < vpin_defensive_threshold < vpin_halt_threshold <= 1.0")
        if self.max_drawdown_ticks <= 0 or self.price_collar_ticks <= 0:
            raise ValueError("max_drawdown_ticks and price_collar_ticks must be > 0")


class MarketMakerStrategy(Protocol):
    """Adapter interface separating strategy logic from any live or simulated exchange."""

    @property
    def agent_id(self) -> str: ...

    def reset(self) -> None: ...

    def on_step(
        self,
        snapshot: L2Snapshot,
        recent_trades: tuple[Trade, ...],
        recent_fills: tuple[Fill, ...],
        inventory: int,
        equity_ticks: float,
        drawdown_ticks: float,
        cancel_to_trade_ratio: float,
    ) -> QuoteIntent: ...
