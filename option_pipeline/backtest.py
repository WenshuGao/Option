from __future__ import annotations

import math

import pandas as pd

import load_csvs

from .types import BacktestRun, ModelFit


def run_backtest(
    model_fit: ModelFit,
    strike_price: int,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
) -> pd.DataFrame:
    return load_csvs.backtest_zscore_midprice_strategy_from_fair_price(
        strike_price=strike_price,
        fair_price_column=model_fit.fair_price_column,
        window=window,
        position_size=position_size,
        entry_z=entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
        source_df=model_fit.data,
    )


def summarize_backtest(
    name: str,
    model_fit: ModelFit,
    backtest: pd.DataFrame,
    strike_price: int,
    window: int,
    position_size: int,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    time_to_expiry_percent: float | None,
) -> BacktestRun:
    pnl = backtest["pnl"]
    pnl_std = pnl.std()
    sharpe = float("nan") if pnl_std == 0 or pd.isna(pnl_std) else pnl.mean() / pnl_std * math.sqrt(len(pnl))
    summary = {
        "strike_price": strike_price,
        "window": window,
        "position_size": position_size,
        "entry_z": entry_z,
        "exit_z": exit_z,
        "stop_z": stop_z,
        "time_to_expiry_percent": time_to_expiry_percent,
        "n_obs": int(len(backtest)),
        "final_pnl": float(backtest["cum_pnl"].iloc[-1]),
        "mean_pnl": float(pnl.mean()),
        "pnl_std": float(pnl_std),
        "sharpe": float(sharpe),
        "max_drawdown": float(backtest["drawdown"].min()),
    }
    return BacktestRun(
        name=name,
        backtest=backtest,
        summary=summary,
        params=model_fit.params,
    )

