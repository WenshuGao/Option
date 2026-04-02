from __future__ import annotations

import pandas as pd

import load_csvs


def build_zscore_signal(
    source_df: pd.DataFrame,
    strike_price: int,
    fair_price_column: str,
    window: int = 100,
    time_to_expiry_percent: float | None = None,
    min_periods: int | None = None,
) -> pd.DataFrame:
    return load_csvs.get_rolling_zscore_from_fair_price(
        strike_price=strike_price,
        fair_price_column=fair_price_column,
        window=window,
        time_to_expiry_percent=time_to_expiry_percent,
        min_periods=min_periods,
        source_df=source_df,
    )

