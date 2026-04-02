from pathlib import Path
import math

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
CSV_FILES = sorted(BASE_DIR.glob("*.csv"))
INVALID_FILES = {}
dfs = {}
df = pd.DataFrame()
voucher_df = pd.DataFrame()
SELECTED_STRIKE_PRICE = 10000
prices_1_0 = pd.DataFrame()
prices_1_1 = pd.DataFrame()
prices_1_2 = pd.DataFrame()
prices = pd.DataFrame()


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


def build_selected_voucher_df(selected_strike_price: int = SELECTED_STRIKE_PRICE) -> pd.DataFrame:
    voucher_frames = [
        frame
        for name, frame in dfs.items()
        if name.startswith("voucher_df") and not frame.empty
    ]
    if not voucher_frames:
        return pd.DataFrame()

    voucher_data = pd.concat(voucher_frames, ignore_index=True)
    voucher_data = voucher_data[voucher_data["strike_price"] == selected_strike_price].copy()
    if voucher_data.empty:
        return pd.DataFrame()

    voucher_data["mid_price"] = (
        voucher_data["bid_price_1"] + voucher_data["ask_price_1"]
    ) / 2
    voucher_data = voucher_data.rename(columns={"underlying_price": "volcanic_rock"})
    voucher_data["implied_vol"] = voucher_data.apply(
        lambda row: implied_volatility_newton_bisection(
            market_price=row["mid_price"],
            S=row["volcanic_rock"],
            K=row["strike_price"],
            T=row["time_to_expiry"],
        ),
        axis=1,
    )
    voucher_data = voucher_data.sort_values("timestamp").set_index("timestamp")
    return voucher_data


def load_dataframes() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    global dfs, df, voucher_df, prices_1_0, prices_1_1, prices_1_2, prices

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
    voucher_df = build_selected_voucher_df()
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


def main() -> None:
    load_dataframes()
    display_dataframes()


if __name__ == "__main__":
    main()
