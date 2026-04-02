from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class MarketContext:
    prices: pd.DataFrame
    all_vouchers: pd.DataFrame
    original_voucher_ivs: pd.DataFrame


@dataclass
class PreparedData:
    market_slice: pd.DataFrame
    oracle_slice: pd.DataFrame
    min_implied_vol: float
    time_to_expiry_percent: float | None


@dataclass
class ModelFit:
    name: str
    data: pd.DataFrame
    fair_price_column: str
    fair_vol_column: str
    params: dict[str, float | list[float] | str]


@dataclass
class BacktestRun:
    name: str
    backtest: pd.DataFrame
    summary: dict[str, float | int | None]
    params: dict[str, float | list[float] | str]

