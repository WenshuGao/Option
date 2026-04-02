from __future__ import annotations

import pandas as pd

import load_csvs

from .types import MarketContext, PreparedData


def prepare_analysis_data(
    context: MarketContext,
    time_to_expiry_percent: float | None = None,
    min_implied_vol: float = 0.01,
) -> PreparedData:
    market_slice = load_csvs.get_voucher_slice_near_first_row(
        time_to_expiry_percent,
        source_df=context.all_vouchers,
    )
    market_slice = market_slice[market_slice["implied_vol"] >= min_implied_vol].copy()

    oracle_slice = context.original_voucher_ivs.copy()
    if time_to_expiry_percent is not None:
        oracle_slice = load_csvs.get_voucher_slice_near_first_row(
            time_to_expiry_percent,
            source_df=oracle_slice,
        )

    return PreparedData(
        market_slice=market_slice,
        oracle_slice=oracle_slice,
        min_implied_vol=min_implied_vol,
        time_to_expiry_percent=time_to_expiry_percent,
    )

