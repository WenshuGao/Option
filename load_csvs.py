from pathlib import Path
import math

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


BASE_DIR = Path(__file__).resolve().parent
CSV_FILES = sorted(BASE_DIR.glob("*.csv"))
INVALID_FILES = {}
dfs = {}
df = pd.DataFrame()
voucher_df = pd.DataFrame()
all_voucher_df = pd.DataFrame()
original_voucher_iv_df = pd.DataFrame()
SELECTED_STRIKE_PRICE = 10000
prices_1_0 = pd.DataFrame()
prices_1_1 = pd.DataFrame()
prices_1_2 = pd.DataFrame()
prices = pd.DataFrame()
TIMESTAMP_PER_DAY = 1_000_000
EXPIRY_TIMESTAMP = 8_000_000


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_call_price_r0(S: float, K: float, T: float, sigma: float) -> float:
    if T <= 0:
        return max(S - K, 0.0)
    if sigma <= 0:
        return max(S - K, 0.0)

    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return S * normal_cdf(d1) - K * normal_cdf(d2)


def vega_r0(S: float, K: float, T: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0

    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_t)
    return S * normal_pdf(d1) * sqrt_t


def implied_volatility_newton_bisection(
    market_price: float,
    S: float,
    K: float,
    T: float,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    if any(pd.isna(value) for value in [market_price, S, K, T]):
        return float("nan")
    if S <= 0 or K <= 0 or T <= 0 or market_price < 0:
        return float("nan")

    intrinsic = max(S - K, 0.0)
    if market_price < intrinsic:
        return float("nan")
    if abs(market_price - intrinsic) < tol:
        return 1e-6

    sigma = 0.2
    for _ in range(max_iter):
        price = bs_call_price_r0(S, K, T, sigma)
        error = price - market_price
        if abs(error) < tol:
            return sigma

        vega = vega_r0(S, K, T, sigma)
        if abs(vega) < 1e-12:
            break

        sigma_new = sigma - error / vega
        if sigma_new <= 0 or not math.isfinite(sigma_new):
            break
        sigma = sigma_new

    low = 1e-6
    high = 5.0
    low_price = bs_call_price_r0(S, K, T, low)
    high_price = bs_call_price_r0(S, K, T, high)
    if market_price < low_price or market_price > high_price:
        return float("nan")

    for _ in range(200):
        mid = (low + high) / 2
        price = bs_call_price_r0(S, K, T, mid)
        error = price - market_price
        if abs(error) < tol:
            return mid
        if price < market_price:
            low = mid
        else:
            high = mid

    return (low + high) / 2


def read_csv_safely(csv_path: Path) -> pd.DataFrame:
    preview = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()[:2]
    if not preview:
        INVALID_FILES[csv_path.stem] = "empty file"
        return pd.DataFrame()

    header = preview[0]
    if "rate limit" in header.lower():
        INVALID_FILES[csv_path.stem] = "file contains a GitHub rate-limit message instead of CSV data"
        return pd.DataFrame()

    sep = ";" if ";" in header and "," not in header else ","
    return pd.read_csv(csv_path, sep=sep)


def build_voucher_dataframe_from_prices(
    prices_df: pd.DataFrame,
    selected_strike_price: int | None = None,
) -> pd.DataFrame:
    if prices_df.empty:
        return pd.DataFrame()

    voucher_rows = prices_df[prices_df["product"].str.contains("VOLCANIC_ROCK_VOUCHER")].copy()
    if voucher_rows.empty:
        return pd.DataFrame()

    underlying_rows = (
        prices_df[prices_df["product"] == "VOLCANIC_ROCK"][["timestamp", "mid_price"]]
        .rename(columns={"mid_price": "volcanic_rock"})
        .drop_duplicates(subset=["timestamp"])
    )

    voucher_data = voucher_rows.merge(underlying_rows, on="timestamp", how="left")
    voucher_data["strike_price"] = voucher_data["product"].str.rsplit("_", n=1).str[-1].astype(int)
    voucher_data["time_to_expiry"] = (
        (EXPIRY_TIMESTAMP - voucher_data["timestamp"]) / TIMESTAMP_PER_DAY / 365
    )
    voucher_data = voucher_data[voucher_data["time_to_expiry"] > 0].copy()
    voucher_data["x"] = 10 * np.log(voucher_data["volcanic_rock"] / voucher_data["strike_price"])
    voucher_data["implied_vol"] = voucher_data.apply(
        lambda row: implied_volatility_newton_bisection(
            market_price=row["mid_price"],
            S=row["volcanic_rock"],
            K=row["strike_price"],
            T=row["time_to_expiry"],
        ),
        axis=1,
    )
    if selected_strike_price is not None:
        voucher_data = voucher_data[voucher_data["strike_price"] == selected_strike_price].copy()
        if voucher_data.empty:
            return pd.DataFrame()
    voucher_data = voucher_data.sort_values(["timestamp", "strike_price"]).set_index("timestamp")
    return voucher_data


def add_fair_vol(
    source_df: pd.DataFrame,
    min_implied_vol: float = 0.01,
) -> tuple[pd.DataFrame, np.ndarray]:
    if source_df.empty:
        return source_df.copy(), np.array([])

    fit_df = source_df[
        source_df["implied_vol"].notna()
        & source_df["x"].notna()
        & (source_df["implied_vol"] >= min_implied_vol)
    ].copy()
    if len(fit_df) < 3:
        result = source_df.copy()
        result["fair_vol"] = float("nan")
        return result, np.array([])

    coefficients = np.polyfit(fit_df["x"], fit_df["implied_vol"], deg=2)
    result = source_df.copy()
    result["fair_vol"] = np.polyval(coefficients, result["x"])
    result["fair_vol"] = result["fair_vol"].clip(lower=0.0)
    result["fair_price"] = result.apply(
        lambda row: bs_call_price_r0(
            S=row["volcanic_rock"],
            K=row["strike_price"],
            T=row["time_to_expiry"],
            sigma=row["fair_vol"],
        ),
        axis=1,
    )
    return result, coefficients


def svi_total_variance(
    k: np.ndarray | pd.Series,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    k_values = np.asarray(k, dtype=float)
    return a + b * (rho * (k_values - m) + np.sqrt((k_values - m) ** 2 + sigma * sigma))


def fit_svi_vol_curve(
    source_df: pd.DataFrame,
    min_implied_vol: float = 0.01,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if source_df.empty:
        return source_df.copy(), {}

    fit_df = source_df[
        source_df["implied_vol"].notna()
        & source_df["volcanic_rock"].notna()
        & source_df["strike_price"].notna()
        & source_df["time_to_expiry"].notna()
        & (source_df["time_to_expiry"] > 0)
        & (source_df["implied_vol"] >= min_implied_vol)
    ].copy()
    if len(fit_df) < 5:
        result = source_df.copy()
        result["svi_total_variance"] = float("nan")
        result["svi_fair_vol"] = float("nan")
        result["svi_fair_price"] = float("nan")
        return result, {}

    fit_df["log_moneyness"] = np.log(fit_df["strike_price"] / fit_df["volcanic_rock"])
    fit_df["total_variance"] = (fit_df["implied_vol"] ** 2) * fit_df["time_to_expiry"]

    k_values = fit_df["log_moneyness"].to_numpy(dtype=float)
    w_values = fit_df["total_variance"].to_numpy(dtype=float)

    initial_guess = np.array(
        [
            max(1e-8, float(np.percentile(w_values, 10)) * 0.5),
            max(1e-6, float((w_values.max() - w_values.min()) / (np.ptp(k_values) + 1e-6))),
            0.0,
            float(np.median(k_values)),
            max(1e-4, float(np.std(k_values))),
        ],
        dtype=float,
    )
    lower_bounds = np.array([-1.0, 1e-8, -0.999, -5.0, 1e-6], dtype=float)
    upper_bounds = np.array([5.0, 50.0, 0.999, 5.0, 5.0], dtype=float)

    def residuals(params: np.ndarray) -> np.ndarray:
        return svi_total_variance(k_values, *params) - w_values

    optimization = least_squares(
        residuals,
        x0=initial_guess,
        bounds=(lower_bounds, upper_bounds),
        max_nfev=20_000,
    )

    a, b, rho, m, sigma = optimization.x
    result = source_df.copy()
    result["log_moneyness"] = np.log(result["strike_price"] / result["volcanic_rock"])
    result["svi_total_variance"] = svi_total_variance(
        result["log_moneyness"],
        a=a,
        b=b,
        rho=rho,
        m=m,
        sigma=sigma,
    )
    result["svi_total_variance"] = result["svi_total_variance"].clip(lower=0.0)
    safe_time = result["time_to_expiry"].where(result["time_to_expiry"] > 0)
    result["svi_fair_vol"] = np.sqrt(result["svi_total_variance"] / safe_time)
    result["svi_fair_price"] = result.apply(
        lambda row: bs_call_price_r0(
            S=row["volcanic_rock"],
            K=row["strike_price"],
            T=row["time_to_expiry"],
            sigma=row["svi_fair_vol"],
        )
        if pd.notna(row["svi_fair_vol"])
        else float("nan"),
        axis=1,
    )
    params = {
        "a": float(a),
        "b": float(b),
        "rho": float(rho),
        "m": float(m),
        "sigma": float(sigma),
    }
    return result, params


def get_voucher_slice_near_first_row(
    time_to_expiry_percent: float | None = None,
    source_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    source = all_voucher_df if source_df is None else source_df
    if source.empty:
        return pd.DataFrame()
    if time_to_expiry_percent is None:
        return source.copy()
    if time_to_expiry_percent < 0:
        raise ValueError("time_to_expiry_percent must be non-negative")

    first_time_to_expiry = source.iloc[0]["time_to_expiry"]
    tolerance = abs(first_time_to_expiry) * time_to_expiry_percent
    return source[
        (source["time_to_expiry"] - first_time_to_expiry).abs() <= tolerance
    ].copy()


def load_original_voucher_iv_data() -> pd.DataFrame:
    frames = []
    for path in [
        BASE_DIR / "voucher_df_day_3_data.csv",
        BASE_DIR / "voucher_df_day_4_and_5-2.csv",
    ]:
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["timestamp", "product", "strike_price", "time_to_expiry", "underlying_price"]
    ).copy()
    combined["mid_price"] = (combined["bid_price_1"] + combined["ask_price_1"]) / 2.0
    combined["volcanic_rock"] = combined["underlying_price"]
    combined["true_implied_vol"] = (
        combined["bid_implied_vol"] + combined["ask_implied_vol"]
    ) / 2.0
    combined["true_fair_price"] = combined.apply(
        lambda row: bs_call_price_r0(
            S=row["underlying_price"],
            K=row["strike_price"],
            T=row["time_to_expiry"],
            sigma=row["true_implied_vol"],
        ),
        axis=1,
    )
    return combined.sort_values(["timestamp", "strike_price"]).set_index("timestamp")


def plot_implied_vol_vs_log_sk(
    time_to_expiry_percent: float | None = None,
    min_implied_vol: float = 0.01,
):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is not installed. Install it to plot implied vol vs 10*log(S/K)."
        ) from exc

    filtered = get_voucher_slice_near_first_row(time_to_expiry_percent)
    if filtered.empty:
        raise ValueError("No voucher rows matched the requested time_to_expiry filter.")

    filtered = filtered[filtered["implied_vol"] >= min_implied_vol].copy()
    if filtered.empty:
        raise ValueError("No voucher rows remained after applying the implied vol filter.")

    fitted, coefficients = add_fair_vol(filtered, min_implied_vol=min_implied_vol)
    if len(coefficients) == 0:
        raise ValueError("Not enough valid rows to fit a quadratic fair vol curve.")

    fig, ax = plt.subplots()
    for strike_price, strike_slice in fitted.groupby("strike_price"):
        ax.scatter(
            strike_slice["x"],
            strike_slice["implied_vol"],
            s=12,
            alpha=0.7,
            label=f"K={strike_price}",
        )
    x_curve = np.linspace(fitted["x"].min(), fitted["x"].max(), 300)
    y_curve = np.polyval(coefficients, x_curve)
    y_curve = np.clip(y_curve, a_min=0.0, a_max=None)
    ax.plot(x_curve, y_curve, color="black", linewidth=2, label="LS parabola")
    ax.set_xlabel("10 * log(S/K)")
    ax.set_ylabel("Implied Volatility")
    ax.set_ylim(bottom=0)
    if time_to_expiry_percent is None:
        ax.set_title(
            f"Implied Vol vs 10*log(S/K), all rows, implied_vol >= {min_implied_vol}"
        )
    else:
        ax.set_title(
            f"Implied Vol vs 10*log(S/K), T within {time_to_expiry_percent:.2%} of first row, implied_vol >= {min_implied_vol}"
        )
    ax.legend(title="Strike", loc="best", fontsize="small")
    fig.tight_layout()
    return ax


def plot_implied_vol_vs_log_sk_svi(
    time_to_expiry_percent: float | None = None,
    min_implied_vol: float = 0.01,
):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is not installed. Install it to plot implied vol vs 10*log(S/K)."
        ) from exc

    filtered = get_voucher_slice_near_first_row(time_to_expiry_percent)
    if filtered.empty:
        raise ValueError("No voucher rows matched the requested time_to_expiry filter.")

    filtered = filtered[filtered["implied_vol"] >= min_implied_vol].copy()
    if filtered.empty:
        raise ValueError("No voucher rows remained after applying the implied vol filter.")

    fitted, params = fit_svi_vol_curve(filtered, min_implied_vol=min_implied_vol)
    if not params:
        raise ValueError("Not enough valid rows to fit an SVI fair vol curve.")

    fig, ax = plt.subplots()
    for strike_price, strike_slice in fitted.groupby("strike_price"):
        ax.scatter(
            strike_slice["x"],
            strike_slice["implied_vol"],
            s=12,
            alpha=0.7,
            label=f"K={strike_price}",
        )

    x_curve = np.linspace(fitted["x"].min(), fitted["x"].max(), 300)
    k_curve = -x_curve / 10.0
    time_reference = float(filtered["time_to_expiry"].median())
    total_variance_curve = svi_total_variance(
        k_curve,
        a=params["a"],
        b=params["b"],
        rho=params["rho"],
        m=params["m"],
        sigma=params["sigma"],
    )
    y_curve = np.sqrt(np.clip(total_variance_curve, a_min=0.0, a_max=None) / time_reference)
    ax.plot(x_curve, y_curve, color="black", linewidth=2, label="SVI fit")

    ax.set_xlabel("10 * log(S/K)")
    ax.set_ylabel("Implied Volatility")
    ax.set_ylim(bottom=0)
    if time_to_expiry_percent is None:
        ax.set_title(
            f"Implied Vol vs 10*log(S/K), all rows, implied_vol >= {min_implied_vol}, SVI fit"
        )
    else:
        ax.set_title(
            f"Implied Vol vs 10*log(S/K), T within {time_to_expiry_percent:.2%} of first row, implied_vol >= {min_implied_vol}, SVI fit"
        )
    ax.legend(title="Strike", loc="best", fontsize="small")
    fig.tight_layout()
    return ax


def plot_implied_vol_distribution(
    bins: int = 100,
    min_implied_vol: float | None = None,
    max_implied_vol: float | None = None,
):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is not installed. Install it to plot the implied vol distribution."
        ) from exc

    if all_voucher_df.empty:
        raise ValueError("No voucher data loaded. Run load_dataframes() first.")

    series = all_voucher_df["implied_vol"].dropna()
    if min_implied_vol is not None:
        series = series[series >= min_implied_vol]
    if max_implied_vol is not None:
        series = series[series <= max_implied_vol]
    if series.empty:
        raise ValueError("No implied vol rows remained after applying the distribution filter.")

    fig, ax = plt.subplots()
    ax.hist(series, bins=bins, edgecolor="black", alpha=0.75)
    ax.set_xlabel("Implied Volatility")
    ax.set_ylabel("Count")
    ax.set_title("Implied Volatility Distribution")
    fig.tight_layout()
    return ax


def plot_mid_minus_fair_price(
    strike_price: int | None = None,
    time_to_expiry_percent: float | None = None,
    figsize: tuple[float, float] = (16, 5),
):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is not installed. Install it to plot mid_price - fair_price."
        ) from exc

    filtered = get_voucher_slice_near_first_row(time_to_expiry_percent)
    if filtered.empty:
        raise ValueError("No voucher rows matched the requested time_to_expiry filter.")

    filtered = filtered.copy()
    if strike_price is not None:
        filtered = filtered[filtered["strike_price"] == strike_price].copy()
        if filtered.empty:
            raise ValueError(f"No voucher rows matched strike_price={strike_price}.")

    filtered["mid_minus_fair_price"] = filtered["mid_price"] - filtered["fair_price"]

    fig, ax = plt.subplots(figsize=figsize)
    for strike_price, strike_slice in filtered.groupby("strike_price"):
        strike_slice = strike_slice.sort_index()
        ax.plot(
            strike_slice.index,
            strike_slice["mid_minus_fair_price"],
            linewidth=0.8,
            alpha=0.9,
            label=f"K={strike_price}",
        )

    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Mid Price - Fair Price")
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    if strike_price is None and time_to_expiry_percent is None:
        ax.set_title("Mid Price - Fair Price vs Timestamp")
    elif strike_price is not None and time_to_expiry_percent is None:
        ax.set_title(f"Mid Price - Fair Price vs Timestamp, K={strike_price}")
    elif strike_price is None and time_to_expiry_percent is not None:
        ax.set_title(
            f"Mid Price - Fair Price vs Timestamp, T within {time_to_expiry_percent:.2%} of first row"
        )
    else:
        ax.set_title(
            f"Mid Price - Fair Price vs Timestamp, K={strike_price}, T within {time_to_expiry_percent:.2%} of first row"
        )
    ax.legend(title="Strike", loc="best", fontsize="small")
    fig.tight_layout()
    return ax


def show_mid_minus_fair_price_plot(
    strike_price: int | None = None,
    time_to_expiry_percent: float | None = None,
    figsize: tuple[float, float] = (16, 5),
):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is not installed. Install it to display the time-series plot."
        ) from exc

    ax = plot_mid_minus_fair_price(
        strike_price=strike_price,
        time_to_expiry_percent=time_to_expiry_percent,
        figsize=figsize,
    )
    plt.show()
    return ax


def get_mid_minus_fair_price_series(
    strike_price: int,
    time_to_expiry_percent: float | None = None,
) -> pd.Series:
    filtered = get_voucher_slice_near_first_row(time_to_expiry_percent)
    if filtered.empty:
        return pd.Series(dtype=float)

    filtered = filtered[filtered["strike_price"] == strike_price].copy()
    if filtered.empty:
        return pd.Series(dtype=float)

    series = (filtered["mid_price"] - filtered["fair_price"]).sort_index()
    series.name = "mid_minus_fair_price"
    return series


def get_spread_series_from_fair_price(
    strike_price: int,
    fair_price_column: str,
    time_to_expiry_percent: float | None = None,
    source_df: pd.DataFrame | None = None,
) -> pd.Series:
    filtered = get_voucher_slice_near_first_row(time_to_expiry_percent, source_df=source_df)
    if filtered.empty:
        return pd.Series(dtype=float)

    filtered = filtered[filtered["strike_price"] == strike_price].copy()
    if filtered.empty or fair_price_column not in filtered.columns:
        return pd.Series(dtype=float)

    filtered = filtered.dropna(subset=["mid_price", fair_price_column])
    if filtered.empty:
        return pd.Series(dtype=float)

    series = (filtered["mid_price"] - filtered[fair_price_column]).sort_index()
    series.name = "mid_minus_fair_price"
    return series


def get_rolling_zscore_from_fair_price(
    strike_price: int,
    fair_price_column: str,
    window: int = 100,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
    source_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if window <= 1:
        raise ValueError("window must be greater than 1")

    series = get_spread_series_from_fair_price(
        strike_price=strike_price,
        fair_price_column=fair_price_column,
        time_to_expiry_percent=time_to_expiry_percent,
        source_df=source_df,
    )
    if series.empty:
        return pd.DataFrame(columns=["spread", "rolling_mean", "rolling_std", "zscore"])

    effective_min_periods = window if min_periods is None else min_periods
    rolling_mean = series.rolling(window=window, min_periods=effective_min_periods).mean()
    rolling_std = series.rolling(window=window, min_periods=effective_min_periods).std()
    zscore = (series - rolling_mean) / rolling_std.replace(0, np.nan)

    return pd.DataFrame(
        {
            "spread": series,
            "rolling_mean": rolling_mean,
            "rolling_std": rolling_std,
            "zscore": zscore,
        }
    )


def get_rolling_zscore(
    strike_price: int = SELECTED_STRIKE_PRICE,
    window: int = 100,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
) -> pd.DataFrame:
    if window <= 1:
        raise ValueError("window must be greater than 1")

    series = get_mid_minus_fair_price_series(
        strike_price=strike_price,
        time_to_expiry_percent=time_to_expiry_percent,
    )
    if series.empty:
        return pd.DataFrame(columns=["spread", "rolling_mean", "rolling_std", "zscore"])

    effective_min_periods = window if min_periods is None else min_periods
    rolling_mean = series.rolling(window=window, min_periods=effective_min_periods).mean()
    rolling_std = series.rolling(window=window, min_periods=effective_min_periods).std()
    zscore = (series - rolling_mean) / rolling_std.replace(0, np.nan)

    result = pd.DataFrame(
        {
            "spread": series,
            "rolling_mean": rolling_mean,
            "rolling_std": rolling_std,
            "zscore": zscore,
        }
    )
    return result


def backtest_zscore_midprice_strategy(
    strike_price: int = 10250,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
) -> pd.DataFrame:
    spread_df = get_rolling_zscore(
        strike_price=strike_price,
        window=window,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
    )
    if spread_df.empty:
        return pd.DataFrame()

    option_df = get_voucher_slice_near_first_row(time_to_expiry_percent)
    option_df = option_df[option_df["strike_price"] == strike_price].copy()
    if option_df.empty:
        return pd.DataFrame()

    option_df = option_df.sort_index()[["mid_price"]]
    backtest = option_df.join(spread_df[["zscore"]], how="inner")
    backtest = backtest.dropna(subset=["zscore"]).copy()
    if backtest.empty:
        return pd.DataFrame()

    positions: list[int] = []
    current_position = 0
    previous_z = float("nan")

    for zscore in backtest["zscore"]:
        if current_position == 0:
            if zscore > entry_z:
                current_position = -position_size
            elif zscore < -entry_z:
                current_position = position_size
        elif current_position > 0:
            crossed_exit = previous_z < -exit_z and zscore >= -exit_z
            hit_stop = zscore <= -stop_z
            if crossed_exit or hit_stop:
                current_position = 0
        else:
            crossed_exit = previous_z > exit_z and zscore <= exit_z
            hit_stop = zscore >= stop_z
            if crossed_exit or hit_stop:
                current_position = 0

        positions.append(current_position)
        previous_z = zscore

    backtest["position"] = positions
    backtest["mid_price_change"] = backtest["mid_price"].diff().fillna(0.0)
    backtest["pnl"] = backtest["position"].shift(1).fillna(0) * backtest["mid_price_change"]
    backtest["cum_pnl"] = backtest["pnl"].cumsum()
    backtest["running_max"] = backtest["cum_pnl"].cummax()
    backtest["drawdown"] = backtest["cum_pnl"] - backtest["running_max"]
    return backtest


def backtest_zscore_midprice_strategy_from_fair_price(
    strike_price: int,
    fair_price_column: str,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
    source_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    spread_df = get_rolling_zscore_from_fair_price(
        strike_price=strike_price,
        fair_price_column=fair_price_column,
        window=window,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
        source_df=source_df,
    )
    if spread_df.empty:
        return pd.DataFrame()

    option_df = get_voucher_slice_near_first_row(time_to_expiry_percent, source_df=source_df)
    option_df = option_df[option_df["strike_price"] == strike_price].copy()
    if option_df.empty:
        return pd.DataFrame()

    option_df = option_df.sort_index()[["mid_price", fair_price_column]]
    backtest = option_df.join(spread_df[["spread", "zscore"]], how="inner")
    backtest = backtest.dropna(subset=["zscore"]).copy()
    if backtest.empty:
        return pd.DataFrame()

    positions: list[int] = []
    current_position = 0
    previous_z = float("nan")

    for zscore in backtest["zscore"]:
        if current_position == 0:
            if zscore > entry_z:
                current_position = -position_size
            elif zscore < -entry_z:
                current_position = position_size
        elif current_position > 0:
            crossed_exit = previous_z < -exit_z and zscore >= -exit_z
            hit_stop = zscore <= -stop_z
            if crossed_exit or hit_stop:
                current_position = 0
        else:
            crossed_exit = previous_z > exit_z and zscore <= exit_z
            hit_stop = zscore >= stop_z
            if crossed_exit or hit_stop:
                current_position = 0

        positions.append(current_position)
        previous_z = zscore

    backtest["position"] = positions
    backtest["mid_price_change"] = backtest["mid_price"].diff().fillna(0.0)
    backtest["pnl"] = backtest["position"].shift(1).fillna(0) * backtest["mid_price_change"]
    backtest["cum_pnl"] = backtest["pnl"].cumsum()
    backtest["running_max"] = backtest["cum_pnl"].cummax()
    backtest["drawdown"] = backtest["cum_pnl"] - backtest["running_max"]
    return backtest


def get_model_backtest_comparison(
    strike_price: int = 10250,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
    min_implied_vol: float = 0.01,
) -> dict[str, object]:
    filtered = get_voucher_slice_near_first_row(time_to_expiry_percent)
    filtered = filtered[filtered["implied_vol"] >= min_implied_vol].copy()
    if filtered.empty:
        raise ValueError("No voucher rows remained after applying the implied vol filter.")

    parabola_df, parabola_coefficients = add_fair_vol(filtered, min_implied_vol=min_implied_vol)
    svi_df, svi_params = fit_svi_vol_curve(filtered, min_implied_vol=min_implied_vol)

    oracle_source = original_voucher_iv_df.copy()
    if oracle_source.empty:
        raise ValueError("Original voucher IV data is unavailable.")
    if time_to_expiry_percent is not None:
        oracle_source = get_voucher_slice_near_first_row(
            time_to_expiry_percent,
            source_df=oracle_source,
        )

    model_specs = {
        "parabola": {
            "source_df": parabola_df,
            "fair_price_column": "fair_price",
            "params": {"coefficients": parabola_coefficients.tolist()},
        },
        "svi": {
            "source_df": svi_df,
            "fair_price_column": "svi_fair_price",
            "params": svi_params,
        },
        "oracle_iv_bs": {
            "source_df": oracle_source,
            "fair_price_column": "true_fair_price",
            "params": {
                "iv_source": "0.5 * (bid_implied_vol + ask_implied_vol)",
                "pricing_model": "Black-Scholes r=0",
            },
        },
    }

    comparisons: dict[str, dict[str, object]] = {}
    for model_name, spec in model_specs.items():
        backtest = backtest_zscore_midprice_strategy_from_fair_price(
            strike_price=strike_price,
            fair_price_column=spec["fair_price_column"],
            window=window,
            position_size=position_size,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=stop_z,
            time_to_expiry_percent=time_to_expiry_percent,
            min_periods=min_periods,
            source_df=spec["source_df"],
        )
        if backtest.empty:
            raise ValueError(f"Backtest produced no rows for model '{model_name}'.")

        pnl = backtest["pnl"]
        pnl_std = pnl.std()
        sharpe = (
            float("nan")
            if pnl_std == 0 or pd.isna(pnl_std)
            else pnl.mean() / pnl_std * math.sqrt(len(pnl))
        )
        comparisons[model_name] = {
            "backtest": backtest,
            "params": spec["params"],
            "summary": {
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
            },
        }

    return comparisons


def plot_model_backtest_comparison(
    strike_price: int = 10250,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
    min_implied_vol: float = 0.01,
    figsize: tuple[float, float] = (16, 6),
):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is not installed. Install it to plot backtest comparison."
        ) from exc

    comparison = get_model_backtest_comparison(
        strike_price=strike_price,
        window=window,
        position_size=position_size,
        entry_z=entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
        min_implied_vol=min_implied_vol,
    )

    fig, ax = plt.subplots(figsize=figsize)
    for model_name, result in comparison.items():
        backtest = result["backtest"]
        ax.plot(backtest.index, backtest["cum_pnl"], linewidth=1.0, label=model_name)

    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Cumulative PnL")
    ax.set_title(
        f"Model Comparison, K={strike_price}, size={position_size}, enter |Z|>{entry_z}, exit@0, stop@{stop_z}"
    )
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    return ax, comparison


def get_backtest_summary(
    strike_price: int = 10250,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
) -> dict:
    backtest = backtest_zscore_midprice_strategy(
        strike_price=strike_price,
        window=window,
        position_size=position_size,
        entry_z=entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
    )
    if backtest.empty:
        raise ValueError("Backtest produced no rows.")

    pnl = backtest["pnl"]
    pnl_std = pnl.std()
    sharpe = float("nan") if pnl_std == 0 or pd.isna(pnl_std) else pnl.mean() / pnl_std * math.sqrt(len(pnl))
    max_drawdown = backtest["drawdown"].min()

    return {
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
        "max_drawdown": float(max_drawdown),
    }


def print_backtest_summary(
    strike_price: int = 10250,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
) -> dict:
    summary = get_backtest_summary(
        strike_price=strike_price,
        window=window,
        position_size=position_size,
        entry_z=entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
    )
    print(f"strike_price: {summary['strike_price']}")
    print(f"window: {summary['window']}")
    print(f"position_size: {summary['position_size']}")
    print(f"entry_z: {summary['entry_z']}")
    print(f"exit_z: {summary['exit_z']}")
    print(f"stop_z: {summary['stop_z']}")
    print(f"time_to_expiry_percent: {summary['time_to_expiry_percent']}")
    print(f"n_obs: {summary['n_obs']}")
    print(f"final_pnl: {summary['final_pnl']}")
    print(f"mean_pnl: {summary['mean_pnl']}")
    print(f"pnl_std: {summary['pnl_std']}")
    print(f"sharpe: {summary['sharpe']}")
    print(f"max_drawdown: {summary['max_drawdown']}")
    return summary


def plot_backtest_cumulative_pnl(
    strike_price: int = 10250,
    window: int = 100,
    position_size: int = 10,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
    stop_z: float = 3.0,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
    figsize: tuple[float, float] = (16, 5),
):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is not installed. Install it to plot backtest returns."
        ) from exc

    backtest = backtest_zscore_midprice_strategy(
        strike_price=strike_price,
        window=window,
        position_size=position_size,
        entry_z=entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
    )
    if backtest.empty:
        raise ValueError("Backtest produced no rows.")

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(backtest.index, backtest["cum_pnl"], linewidth=0.9, color="tab:blue")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Cumulative PnL")
    ax.set_title(
        f"Cumulative PnL, K={strike_price}, size={position_size}, enter |Z|>{entry_z}, exit@0, stop@{stop_z}, pure mid-price"
    )
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    fig.tight_layout()
    return ax


def get_stationarity_test_results(
    strike_price: int = SELECTED_STRIKE_PRICE,
    time_to_expiry_percent: float | None = None,
    use_returns: bool = False,
) -> dict:
    from scipy import stats
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import adfuller

    series = get_mid_minus_fair_price_series(
        strike_price=strike_price,
        time_to_expiry_percent=time_to_expiry_percent,
    ).dropna()
    if len(series) < 3:
        raise ValueError("Not enough observations to run the tests.")

    test_series = series.diff().dropna() if use_returns else series
    if len(test_series) < 3:
        raise ValueError("Not enough observations to run the selected test mode.")

    adf_result = adfuller(test_series, autolag="AIC")

    values = test_series.to_numpy()
    y = values[1:]
    x = values[:-1]
    corr = ((x - x.mean()) * (y - y.mean())).sum() / (
        ((x - x.mean()) ** 2).sum() * ((y - y.mean()) ** 2).sum()
    ) ** 0.5
    n = len(y)
    t_stat = corr * ((n - 2) / (1 - corr**2)) ** 0.5
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 2)
    ols_model = sm.OLS(y, sm.add_constant(x)).fit()

    return {
        "strike_price": strike_price,
        "time_to_expiry_percent": time_to_expiry_percent,
        "use_returns": use_returns,
        "n_obs": int(len(test_series)),
        "adf_stat": float(adf_result[0]),
        "adf_pvalue": float(adf_result[1]),
        "adf_usedlag": int(adf_result[2]),
        "adf_critical_values": {k: float(v) for k, v in adf_result[4].items()},
        "lag1_corr": float(corr),
        "lag1_t_stat": float(t_stat),
        "lag1_pvalue": float(p_value),
        "lag1_beta": float(ols_model.params[1]),
        "lag1_intercept": float(ols_model.params[0]),
        "lag1_r2": float(ols_model.rsquared),
    }


def print_stationarity_test_results(
    strike_price: int = SELECTED_STRIKE_PRICE,
    time_to_expiry_percent: float | None = None,
    use_returns: bool = False,
) -> dict:
    results = get_stationarity_test_results(
        strike_price=strike_price,
        time_to_expiry_percent=time_to_expiry_percent,
        use_returns=use_returns,
    )

    print(f"strike_price: {results['strike_price']}")
    print(f"time_to_expiry_percent: {results['time_to_expiry_percent']}")
    print(f"use_returns: {results['use_returns']}")
    print(f"n_obs: {results['n_obs']}")
    print(f"ADF statistic: {results['adf_stat']}")
    print(f"ADF p-value: {results['adf_pvalue']}")
    print(f"ADF used lags: {results['adf_usedlag']}")
    print(f"ADF critical values: {results['adf_critical_values']}")
    print(f"Lag-1 correlation: {results['lag1_corr']}")
    print(f"Lag-1 t-stat: {results['lag1_t_stat']}")
    print(f"Lag-1 p-value: {results['lag1_pvalue']}")
    print(f"Lag-1 OLS beta: {results['lag1_beta']}")
    print(f"Lag-1 OLS intercept: {results['lag1_intercept']}")
    print(f"Lag-1 OLS R^2: {results['lag1_r2']}")
    return results


def load_dataframes() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    global dfs, df, voucher_df, all_voucher_df, original_voucher_iv_df, prices_1_0, prices_1_1, prices_1_2, prices

    INVALID_FILES.clear()
    dfs = {csv_path.stem: read_csv_safely(csv_path) for csv_path in CSV_FILES}
    prices_1_0 = pd.read_csv(BASE_DIR / "prices_round_3_day_0.csv", delimiter=";")
    prices_1_1 = pd.read_csv(BASE_DIR / "prices_round_3_day_1.csv", delimiter=";")
    prices_1_1["timestamp"] += 1000000
    prices_1_2 = pd.read_csv(BASE_DIR / "prices_round_3_day_2.csv", delimiter=";")
    prices_1_2["timestamp"] += 2000000
    prices = pd.concat([prices_1_0, prices_1_1, prices_1_2], ignore_index=True)
    dfs["prices"] = prices
    df = next((frame for frame in dfs.values() if not frame.empty), pd.DataFrame())
    all_voucher_df = build_voucher_dataframe_from_prices(prices)
    all_voucher_df, _ = add_fair_vol(all_voucher_df)
    original_voucher_iv_df = load_original_voucher_iv_data()
    voucher_df = all_voucher_df[all_voucher_df["strike_price"] == SELECTED_STRIKE_PRICE].copy()
    return dfs, df


def display_dataframes() -> None:
    if not dfs:
        print("No CSV files found.")
        return

    if INVALID_FILES:
        print("Skipped invalid CSV sources:")
        for name, reason in INVALID_FILES.items():
            print(f"- {name}: {reason}")

    for name, frame in dfs.items():
        print(f"\n=== {name} ===")
        print(f"shape: {frame.shape}")
        if frame.empty:
            print("Empty DataFrame")
        else:
            print(frame.head())

    print(f"\n=== voucher_df (strike_price={SELECTED_STRIKE_PRICE}) ===")
    print(f"shape: {voucher_df.shape}")
    if voucher_df.empty:
        print("Empty DataFrame")
    else:
        print(voucher_df.head())

    print("\n=== all_voucher_df ===")
    print(f"shape: {all_voucher_df.shape}")
    if all_voucher_df.empty:
        print("Empty DataFrame")
    else:
        print(all_voucher_df.head())


def main() -> None:
    load_dataframes()
    display_dataframes()


if __name__ == "__main__":
    main()
