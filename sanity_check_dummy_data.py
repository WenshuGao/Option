from __future__ import annotations

import math

import numpy as np
import pandas as pd

import load_csvs


STRIKES = [9500, 9750, 10000, 10250, 10500]


def true_smile(x: np.ndarray) -> np.ndarray:
    # A deliberately symmetric smile around ATM for sanity-checking.
    return 0.145 + 0.02 * x * x


def make_dummy_prices(
    timestamps: np.ndarray,
    spot_start: float = 10_000.0,
    spot_sigma: float = 60.0,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []

    spots = spot_start + np.cumsum(rng.normal(0.0, spot_sigma, size=len(timestamps)))
    spots = np.clip(spots, 9_300.0, 10_700.0)

    for timestamp, spot in zip(timestamps, spots):
        rows.append(
            {
                "day": 0,
                "timestamp": int(timestamp),
                "product": "VOLCANIC_ROCK",
                "mid_price": float(spot),
            }
        )

        time_to_expiry = (load_csvs.EXPIRY_TIMESTAMP - timestamp) / load_csvs.TIMESTAMP_PER_DAY / 365
        for strike in STRIKES:
            x = 10 * math.log(spot / strike)
            sigma = float(true_smile(np.array([x]))[0])
            option_mid = load_csvs.bs_call_price_r0(
                S=float(spot),
                K=float(strike),
                T=float(time_to_expiry),
                sigma=sigma,
            )
            rows.append(
                {
                    "day": 0,
                    "timestamp": int(timestamp),
                    "product": f"VOLCANIC_ROCK_VOUCHER_{strike}",
                    "mid_price": float(option_mid),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    timestamps = np.arange(100_000, 900_000, 10_000)
    dummy_prices = make_dummy_prices(timestamps=timestamps)
    voucher_df = load_csvs.build_voucher_dataframe_from_prices(dummy_prices)
    fitted_df, coefficients = load_csvs.add_fair_vol(voucher_df, min_implied_vol=0.01)

    expected_vol = true_smile(voucher_df["x"].to_numpy())
    recovered_vol = voucher_df["implied_vol"].to_numpy()

    print("Dummy data sanity check")
    print(f"rows: {len(voucher_df)}")
    print(f"timestamps: {voucher_df.index.nunique()}")
    print(f"strikes: {sorted(voucher_df['strike_price'].unique().tolist())}")
    print(f"max_abs_iv_error: {np.max(np.abs(recovered_vol - expected_vol)):.10f}")
    print(f"mean_abs_iv_error: {np.mean(np.abs(recovered_vol - expected_vol)):.10f}")
    print(f"fitted_coefficients: {coefficients}")
    print()
    print(
        fitted_df[
            [
                "strike_price",
                "volcanic_rock",
                "x",
                "implied_vol",
                "fair_vol",
                "mid_price",
                "fair_price",
            ]
        ].head(10)
    )


if __name__ == "__main__":
    main()
