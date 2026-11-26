"""ATLAS Risk & Market Data helpers (Yahoo / yfinance)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from atlas_config import ASSET_CLASS, BOND_DURATION, ticker_currency

try:
    import yfinance as yf
except Exception:
    yf = None

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None

# Session-friendly caches without requiring streamlit at import time
_PRICE_CACHE: dict[str, float] = {}
_HIST_CACHE: dict[tuple[str, str], pd.DataFrame] = {}
_DEMO_PRICES: dict[str, float] = {}


def clear_market_caches() -> None:
    _PRICE_CACHE.clear()
    _HIST_CACHE.clear()
    try:
        import streamlit as st
        st.cache_data.clear()
    except Exception:
        pass


def demo_prices_in_use() -> bool:
    return bool(_DEMO_PRICES)


def fx_is_approximate() -> bool:
    return False


def _strip_tz(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index)
    if getattr(idx, "tz", None) is not None:
        try:
            return idx.tz_convert(None)
        except Exception:
            try:
                return idx.tz_localize(None)
            except Exception:
                return pd.DatetimeIndex(
                    [pd.Timestamp(x).replace(tzinfo=None) if getattr(x, "tzinfo", None) else x for x in idx]
                )
    return idx


def fetch_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    key = (ticker, period)
    if key in _HIST_CACHE:
        return _HIST_CACHE[key].copy()
    if yf is None:
        return pd.DataFrame()
    try:
        df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True, actions=False)
        if df is None or df.empty or "Close" not in df.columns:
            return pd.DataFrame()
        out = df[["Close"]].dropna()
        out.index = _strip_tz(out.index)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        _HIST_CACHE[key] = out
        return out.copy()
    except Exception:
        return pd.DataFrame()


def get_last_price(ticker: str) -> float:
    if ticker in _PRICE_CACHE:
        return float(_PRICE_CACHE[ticker])
    h = fetch_history(ticker, "5d")
    if not h.empty:
        px = float(h["Close"].iloc[-1])
        if px == px and px > 0:
            _PRICE_CACHE[ticker] = px
            return px
    if ticker in _DEMO_PRICES:
        return float(_DEMO_PRICES[ticker])
    return float("nan")


def prefetch_prices(tickers: list[str]) -> None:
    for t in dict.fromkeys(tickers):
        if t:
            get_last_price(t)


def eur_per_unit(ccy: str) -> float:
    return 1.0 if (ccy or "EUR").upper() == "EUR" else 0.92


def price_in_eur(ticker: str) -> float:
    px = get_last_price(ticker)
    if px != px:
        return float("nan")
    ccy = ticker_currency(ticker)
    return float(px) * float(eur_per_unit(ccy))


def holdings_to_weights(holdings: dict, prices: dict[str, float] | None = None) -> dict[str, float]:
    values: dict[str, float] = {}
    for t, h in (holdings or {}).items():
        qty = float((h or {}).get("qty", 0) or 0)
        if qty <= 0:
            continue
        if prices and t in prices and prices[t] == prices[t] and prices[t] > 0:
            px = float(prices[t])
        else:
            px = price_in_eur(t)
        if px == px and px > 0:
            values[t] = qty * px
    total = sum(values.values())
    if total <= 0:
        return {}
    return {t: v / total for t, v in values.items()}


def portfolio_returns(weights: dict[str, float], period: str = "3y") -> tuple[pd.Series, pd.DataFrame]:
    frames = {}
    for t in weights:
        h = fetch_history(t, period)
        if not h.empty and len(h) > 20:
            frames[t] = h["Close"].astype(float).pct_change().dropna()
    if not frames:
        return pd.Series(dtype=float), pd.DataFrame()
    df = pd.DataFrame(frames).dropna(how="all")
    min_count = max(1, int(len(frames) * 0.7))
    df = df.dropna(thresh=min_count).fillna(0.0)
    w = np.array([weights.get(t, 0.0) for t in df.columns])
    w = w / w.sum() if w.sum() > 0 else w
    port = (df * w).sum(axis=1)
    return port, df


def average_pairwise_correlation(rets: pd.DataFrame) -> float:
    if rets is None or rets.empty or rets.shape[1] < 2:
        return float("nan")
    c = rets.corr()
    vals = []
    cols = list(c.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = c.iloc[i, j]
            if v == v:
                vals.append(float(v))
    return float(np.mean(vals)) if vals else float("nan")


def historical_var_cvar(returns: pd.Series, alpha: float = 0.05) -> tuple[float, float]:
    if returns is None or getattr(returns, "empty", True) or len(returns) < 20:
        return float("nan"), float("nan")
    sorted_r = np.sort(returns.values)
    idx = max(0, int(np.floor(alpha * len(sorted_r))) - 1)
    var = -float(sorted_r[idx])
    cvar = -float(sorted_r[: idx + 1].mean()) if idx >= 0 else var
    return var, cvar


def max_drawdown(returns: pd.Series) -> float:
    if returns is None or getattr(returns, "empty", True):
        return float("nan")
    equity = (1.0 + returns).cumprod()
    dd = equity / equity.cummax() - 1.0
    return float(dd.min())


def volatility_band(ann_vol: float) -> str:
    if ann_vol != ann_vol:
        return "unbekannt"
    if ann_vol < 0.12:
        return "\U0001f7e2 eher ruhig"
    if ann_vol < 0.22:
        return "\U0001f7e1 mittel"
    return "\U0001f534 eher unruhig"


def component_risk(weights: dict[str, float], period: str | pd.DataFrame = "1y") -> pd.DataFrame:
    if isinstance(period, pd.DataFrame):
        rets = period
    else:
        _, rets = portfolio_returns(weights, str(period))
    if rets is None or rets.empty or rets.shape[1] < 2:
        return pd.DataFrame()
    w = np.array([weights.get(t, 0.0) for t in rets.columns])
    w = w / w.sum() if w.sum() > 0 else w
    cov = rets.cov().values * 252
    port_var = float(w @ cov @ w)
    port_vol = float(np.sqrt(port_var)) if port_var > 0 else 0.0
    if port_vol <= 0:
        return pd.DataFrame()
    mcr = (cov @ w) / port_vol
    ccr = w * mcr
    pct = ccr / port_vol * 100
    return pd.DataFrame({
        "Ticker": list(rets.columns),
        "Gewicht %": w * 100,
        "Risk Contribution %": pct,
    }).sort_values("Risk Contribution %", ascending=False)


def stress_test(weights: dict[str, float], shocks: dict[str, float]) -> dict[str, Any]:
    impact = 0.0
    details = []
    for t, w in (weights or {}).items():
        shock = shocks.get(t)
        if shock is None:
            ac = ASSET_CLASS.get(t, "Other")
            shock = shocks.get(ac, 0.0)
        shock = float(shock or 0.0)
        pnl = float(w) * shock
        impact += pnl
        details.append({"Ticker": t, "Gewicht": w, "Shock %": shock * 100, "Beitrag %": pnl * 100})
    return {"portfolio_impact": impact, "details": pd.DataFrame(details)}


def monte_carlo_portfolio(returns: pd.Series, n_sims: int = 3000, horizon_days: int = 252) -> pd.DataFrame:
    if returns is None or getattr(returns, "empty", True) or len(returns) < 30:
        return pd.DataFrame()
    mu = float(returns.mean())
    sigma = float(returns.std(ddof=1))
    rng = np.random.default_rng(42)
    shocks = rng.normal(mu, sigma, size=(n_sims, horizon_days))
    paths = np.cumprod(1 + shocks, axis=1)
    final = paths[:, -1] - 1
    return pd.DataFrame({"Final Return": final})


def package_stats(weights: dict[str, float], period: str = "5y") -> dict[str, float]:
    port, _ = portfolio_returns(weights, period)
    if port is None or getattr(port, "empty", True) or len(port) < 30:
        return {"ann": float("nan"), "vol": float("nan")}
    years = max(len(port) / 252.0, 1 / 252.0)
    total = float((1 + port).prod() - 1)
    ann = (1 + total) ** (1 / years) - 1 if total > -1 else float("nan")
    vol = float(port.std(ddof=1) * np.sqrt(252))
    return {"ann": ann, "vol": vol}


HISTORICAL_EVENTS: dict[str, dict[str, float]] = {
    "Finanzkrise 2008": {
        "Equity": -0.42, "Fixed Income": 0.05, "Commodity": -0.25,
        "Real Estate": -0.35, "Other": -0.25, "GLD": 0.05, "IAU": 0.05,
    },
    "COVID-Crash M\u00e4rz 2020": {
        "Equity": -0.30, "Fixed Income": 0.02, "Commodity": -0.20,
        "Real Estate": -0.28, "Other": -0.20, "GLD": 0.04, "IAU": 0.04,
    },
    "Zinswende 2022": {
        "Equity": -0.18, "Fixed Income": -0.13, "Commodity": 0.05,
        "Real Estate": -0.22, "Other": -0.10, "TLT": -0.30, "AGG": -0.12, "BND": -0.12,
    },
    "Tech-Crash 2022": {
        "Equity": -0.25, "Fixed Income": -0.05, "Commodity": 0.0,
        "Real Estate": -0.15, "Other": -0.10, "QQQ": -0.33, "NVDA": -0.50, "XLK": -0.30,
    },
}


def what_if_trade(
    weights: dict[str, float],
    ticker: str,
    trade_weight: float,
    period: str = "3y",
) -> dict[str, float]:
    out = {"vol_before": float("nan"), "vol_after": float("nan"),
           "var_before": float("nan"), "var_after": float("nan")}
    base = {t: float(w) for t, w in (weights or {}).items() if float(w) > 0}
    s = sum(base.values())
    if s > 0:
        base = {t: w / s for t, w in base.items()}
    after = dict(base)
    if trade_weight >= 0:
        scale = max(0.0, 1.0 - trade_weight)
        after = {t: w * scale for t, w in after.items()}
        after[ticker] = after.get(ticker, 0.0) + trade_weight
    else:
        sell = min(abs(trade_weight), after.get(ticker, 0.0))
        after[ticker] = after.get(ticker, 0.0) - sell
        after = {t: w for t, w in after.items() if w > 1e-12}
        s2 = sum(after.values())
        if s2 > 0:
            after = {t: w / s2 for t, w in after.items()}
    s3 = sum(after.values())
    if s3 > 0:
        after = {t: w / s3 for t, w in after.items()}

    def _stats(w: dict[str, float]) -> tuple[float, float]:
        if not w:
            return float("nan"), float("nan")
        rets, _ = portfolio_returns(w, period)
        if rets is None or getattr(rets, "empty", True) or len(rets) < 40:
            return float("nan"), float("nan")
        vol = float(rets.std(ddof=1) * (252 ** 0.5))
        var, _ = historical_var_cvar(rets, 0.05)
        return vol, float(var)

    out["vol_before"], out["var_before"] = _stats(base)
    out["vol_after"], out["var_after"] = _stats(after)
    return out


def equity_beta(weights: dict[str, float], benchmark: str = "SPY", period: str = "3y") -> float:
    if not weights:
        return float("nan")
    port, _ = portfolio_returns(weights, period)
    bm = fetch_history(benchmark, period)
    if port is None or getattr(port, "empty", True) or bm is None or bm.empty:
        return float("nan")
    try:
        bclose = bm["Close"].astype(float).pct_change().dropna()
    except Exception:
        return float("nan")
    aligned = pd.concat([port.rename("p"), bclose.rename("b")], axis=1).dropna()
    if len(aligned) < 40:
        return float("nan")
    cov = aligned["p"].cov(aligned["b"])
    var_b = aligned["b"].var(ddof=1)
    if var_b is None or var_b <= 0 or cov != cov:
        return float("nan")
    return float(cov / var_b)
