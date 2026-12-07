"""SANOS leave-strikes-out regression. Synthetic books only.

The default mid weight is the paper's ``PAPER_EPS``. With that setting the linear programme
has a large optimal face: the solver returns a point at the ask edge of the outermost quotes,
and held-out strikes beyond the last remaining quote are over-priced by about 10 percent.
``HELDOUT_EPS`` is an opt-in that pulls the fit towards the mid and raises the beyond-last-quote
in-spread share. ``docs/notes/sanos_heldout_eps.md`` has the benchmark behind these thresholds.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from volsurface import bs
from volsurface.arbitrage import check_surface
from volsurface.core.types import ArbTol, MarketData
from volsurface.fit.sanos import DEFAULT_EPS, HELDOUT_EPS, PAPER_EPS, SanosFitter
from volsurface.models.heston import Heston

_FORWARD = 100.0
_MATURITIES = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
_NOISE = 0.005  # relative noise on each out-of-the-money mid
_HALF = 0.02  # half-spread as a share of the out-of-the-money price
_HELD_OUT = 0.2
_SEEDS = range(6)


def _book(kind: str, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Noisy out-of-the-money quotes, and a mask of the 20 percent of strikes per expiry left out of the fit."""
    rng = np.random.default_rng(seed)
    model = Heston(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)
    rows = []
    for maturity in _MATURITIES:
        log_k = np.linspace(-2.5, 1.5, 31) * 0.2 * np.sqrt(maturity)
        strike = _FORWARD * np.exp(log_k)
        otm = np.where(log_k < 0.0, "put", "call")
        if kind == "bs":
            price = np.asarray(bs.price(_FORWARD, strike, maturity, 0.2, 1.0, otm), dtype=float)
        else:
            price = np.asarray(model.price(_FORWARD, strike, maturity, 1.0, otm), dtype=float)
        mid = price * (1.0 + _NOISE * rng.standard_normal(strike.size))
        half = np.maximum(_HALF * price, 1e-4)
        for i in range(strike.size):
            rows.append(
                {
                    "T": maturity,
                    "K": float(strike[i]),
                    "kind": str(otm[i]),
                    "bid": float(mid[i] - half[i]),
                    "ask": float(mid[i] + half[i]),
                    "price": float(mid[i]),
                    "k": float(log_k[i]),
                    "F": _FORWARD,
                    "df": 1.0,
                    "expiry": f"T{maturity}",
                }
            )
    quotes = pd.DataFrame(rows)
    pick = np.random.default_rng(10_000 + seed)
    held = np.zeros(len(quotes), dtype=bool)
    for _, index in quotes.groupby("T").groups.items():
        index = np.asarray(list(index))
        held[pick.choice(index, size=round(_HELD_OUT * index.size), replace=False)] = True
    return quotes, held


def _market(quotes: pd.DataFrame) -> MarketData:
    def flat(level):
        return lambda t: np.full(np.shape(t), level, dtype=float)

    return MarketData(
        asof=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        quotes=quotes.reset_index(drop=True),
        F=flat(_FORWARD),
        df=flat(1.0),
        F_err=None,
        day_count="ACT/365",
    )


def _normalised_bounds(quotes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    parity = np.where(quotes["kind"] == "put", 1.0 - quotes["K"] / _FORWARD, 0.0)
    return quotes["bid"].to_numpy() / _FORWARD + parity, quotes["ask"].to_numpy() / _FORWARD + parity


def _in_spread(surface, quotes: pd.DataFrame) -> np.ndarray:
    lo, hi = _normalised_bounds(quotes)
    model = np.array(
        [float(surface.call([t], [k])[0, 0]) for t, k in zip(quotes["T"], quotes["k"], strict=True)]
    )
    return (model >= lo - 1e-10) & (model <= hi + 1e-10)


def _beyond_last_quote(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """True where a held-out strike lies outside the remaining training strikes of its expiry."""
    lo = train.groupby("T")["K"].min()
    hi = train.groupby("T")["K"].max()
    return (test["K"].to_numpy() < lo.loc[test["T"]].to_numpy() - 1e-9) | (
        test["K"].to_numpy() > hi.loc[test["T"]].to_numpy() + 1e-9
    )


def _edge_position(surface, quotes: pd.DataFrame) -> float:
    """Mean |model - mid| / half-spread of the outermost training quote on each side of each expiry."""
    lo, hi = _normalised_bounds(quotes)
    model = np.array(
        [float(surface.call([t], [k])[0, 0]) for t, k in zip(quotes["T"], quotes["k"], strict=True)]
    )
    position = np.abs(model - 0.5 * (lo + hi)) / (0.5 * (hi - lo))
    ends = []
    for _, index in quotes.groupby("T").groups.items():
        by_strike = sorted(index, key=lambda i: quotes["K"].iloc[i])
        ends += [by_strike[0], by_strike[-1]]
    return float(np.mean(position[ends]))


def _fit_heldout(kind: str, eps: float, eta: float = 0.25):
    """Mean beyond-last-quote in-spread share, edge position, and overall held-out share."""
    beyond, edges, overall = [], [], []
    n_beyond = 0
    for seed in _SEEDS:
        quotes, held = _book(kind, seed)
        train, test = quotes[~held].reset_index(drop=True), quotes[held].reset_index(drop=True)
        surface = SanosFitter(eta=eta, eps=eps).fit(_market(train)).surface
        inside = _in_spread(surface, test)
        mask = _beyond_last_quote(train, test)
        n_beyond += int(mask.sum())
        if mask.any():
            beyond.append(float(inside[mask].mean()))
        overall.append(float(inside.mean()))
        edges.append(_edge_position(surface, train))
    if not beyond:
        raise AssertionError("these seeds left no held-out strike beyond the last remaining quote")
    return float(np.mean(beyond)), float(np.mean(edges)), float(np.mean(overall)), n_beyond


@pytest.mark.parametrize("kind", ["bs", "heston"])
def test_heldout_eps_improves_beyond_last_quote_in_spread(kind):
    """The opt-in mid weight raises the beyond-last-quote held-out share over the paper default."""
    opt_beyond, opt_edge, opt_all, n_beyond = _fit_heldout(kind, HELDOUT_EPS)
    paper_beyond, paper_edge, paper_all, _ = _fit_heldout(kind, DEFAULT_EPS)
    # Measured on these seeds at noise 0.5 percent and a 2 percent half-spread, eta 0.25:
    # beyond-last-quote share rises from well below 0.3 to well above 0.7; edge position
    # falls from 0.66-0.77 to about 0. Measured n_beyond is about 20 over six seeds.
    assert n_beyond >= 10
    assert paper_edge > 0.4
    assert opt_edge < 0.2
    assert opt_beyond >= paper_beyond + 0.3
    assert opt_beyond >= 0.5
    assert opt_all >= paper_all


def test_default_eps_is_the_paper_setting_and_heldout_eps_is_the_opt_in():
    quotes, held = _book("bs", 0)
    result = SanosFitter(eta=0.1).fit(_market(quotes[~held]))
    assert result.detail["eps"] == DEFAULT_EPS
    assert DEFAULT_EPS == PAPER_EPS == 1e-8
    assert HELDOUT_EPS == 0.01
    assert HELDOUT_EPS > DEFAULT_EPS
    with pytest.raises(ValueError, match="eps must be positive"):
        SanosFitter(eps=0.0)


@pytest.mark.parametrize("kind", ["bs", "heston"])
@pytest.mark.parametrize("eps", [DEFAULT_EPS, HELDOUT_EPS])
def test_leave_strikes_out_fit_has_no_static_arbitrage(kind, eps):
    quotes, held = _book(kind, 1)
    surface = SanosFitter(eta=0.25, eps=eps).fit(_market(quotes[~held])).surface
    times = np.linspace(0.05, 2.0, 30)
    log_k = np.linspace(-0.10, 0.06, 81)
    report = check_surface(surface, times, log_k, tol=ArbTol(price=1e-9))
    assert report.ok
    assert report.violations.empty
