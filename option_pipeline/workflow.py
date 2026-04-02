from __future__ import annotations

import numpy as np

import load_csvs

from .backtest import run_backtest, summarize_backtest
from .parabola_model import fit_parabola_model
from .data_loader import load_market_context
from .preprocess import prepare_analysis_data
from .svi_model import fit_svi_model
from .types import BacktestRun, MarketContext, ModelFit, PreparedData


def fit_all_models(prepared: PreparedData) -> dict[str, ModelFit]:
    return {
        "parabola": fit_parabola_model(prepared.market_slice, prepared.min_implied_vol),
        "svi": fit_svi_model(prepared.market_slice, prepared.min_implied_vol),
        "oracle_iv_bs": ModelFit(
            name="oracle_iv_bs",
            data=prepared.oracle_slice,
            fair_price_column="true_fair_price",
            fair_vol_column="true_implied_vol",
            params={
                "iv_source": "0.5 * (bid_implied_vol + ask_implied_vol)",
                "pricing_model": "Black-Scholes r=0",
            },
        ),
    }


def run_analysis_pipeline(
    strike_price: int = 10250,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_implied_vol: float = 0.01,
    min_periods: int | None = None,
) -> dict[str, object]:
    context = load_market_context()
    prepared = prepare_analysis_data(
        context=context,
        time_to_expiry_percent=time_to_expiry_percent,
        min_implied_vol=min_implied_vol,
    )
    models = fit_all_models(prepared)
    backtests = compare_backtests(
        models=models,
        strike_price=strike_price,
        window=window,
        position_size=position_size,
        entry_z=entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
    )
    return {
        "context": context,
        "prepared": prepared,
        "models": models,
        "backtests": backtests,
    }


def compare_backtests(
    models: dict[str, ModelFit],
    strike_price: int = 10250,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
) -> dict[str, BacktestRun]:
    results: dict[str, BacktestRun] = {}
    for name, model_fit in models.items():
        backtest = run_backtest(
            model_fit=model_fit,
            strike_price=strike_price,
            window=window,
            position_size=position_size,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=stop_z,
            time_to_expiry_percent=time_to_expiry_percent,
            min_periods=min_periods,
        )
        results[name] = summarize_backtest(
            name=name,
            model_fit=model_fit,
            backtest=backtest,
            strike_price=strike_price,
            window=window,
            position_size=position_size,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=stop_z,
            time_to_expiry_percent=time_to_expiry_percent,
        )
    return results


def plot_fit_diagnostics(models: dict[str, ModelFit], prepared: PreparedData):
    import matplotlib.pyplot as plt

    filtered = prepared.market_slice
    x_grid = np.linspace(filtered["x"].min(), filtered["x"].max(), 400)

    parabola_coefficients = models["parabola"].params["coefficients"]
    parabola_curve = np.polyval(parabola_coefficients, x_grid)
    parabola_curve = np.clip(parabola_curve, 0.0, None)

    svi_params = models["svi"].params
    k_grid = -x_grid / 10.0
    time_reference = float(filtered["time_to_expiry"].median())
    svi_w_curve = load_csvs.svi_total_variance(
        k_grid,
        a=svi_params["a"],
        b=svi_params["b"],
        rho=svi_params["rho"],
        m=svi_params["m"],
        sigma=svi_params["sigma"],
    )
    svi_curve = np.sqrt(np.clip(svi_w_curve, 0.0, None) / time_reference)

    parabola_df = models["parabola"].data.copy()
    svi_df = models["svi"].data.copy()
    parabola_df["residual"] = parabola_df["implied_vol"] - parabola_df["fair_vol"]
    svi_df["residual"] = svi_df["implied_vol"] - svi_df["svi_fair_vol"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex="col")
    for strike_price, strike_slice in filtered.groupby("strike_price"):
        strike_slice = strike_slice.sort_values("x")
        axes[0, 0].scatter(strike_slice["x"], strike_slice["implied_vol"], s=8, alpha=0.35, label=f"K={strike_price}")
        axes[0, 1].scatter(strike_slice["x"], strike_slice["implied_vol"], s=8, alpha=0.35, label=f"K={strike_price}")
        axes[1, 0].scatter(
            parabola_df.loc[strike_slice.index, "x"],
            parabola_df.loc[strike_slice.index, "residual"],
            s=8,
            alpha=0.35,
        )
        axes[1, 1].scatter(
            svi_df.loc[strike_slice.index, "x"],
            svi_df.loc[strike_slice.index, "residual"],
            s=8,
            alpha=0.35,
        )

    axes[0, 0].plot(x_grid, parabola_curve, color="black", linewidth=2, label="LS parabola")
    axes[0, 1].plot(x_grid, svi_curve, color="black", linewidth=2, label="SVI fit")
    axes[0, 0].set_title("Parabola Fit")
    axes[0, 1].set_title("SVI Fit")
    axes[1, 0].set_title("Parabola Residuals")
    axes[1, 1].set_title("SVI Residuals")
    for ax in axes[0]:
        ax.set_ylabel("Implied Volatility")
        ax.legend(fontsize="small")
    for ax in axes[1]:
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
        ax.set_xlabel("10 * log(S/K)")
        ax.set_ylabel("IV Residual")
    fig.tight_layout()
    return fig, axes


def plot_backtest_curves(results: dict[str, BacktestRun], strike_price: int):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(16, 6))
    for name, result in results.items():
        ax.plot(result.backtest.index, result.backtest["cum_pnl"], linewidth=1.0, label=name)
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Cumulative PnL")
    ax.set_title(f"Backtest Comparison, K={strike_price}")
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    return fig, ax
