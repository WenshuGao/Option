from __future__ import annotations

import load_csvs

from .types import MarketContext


def load_market_context() -> MarketContext:
    load_csvs.load_dataframes()
    return MarketContext(
        prices=load_csvs.prices.copy(),
        all_vouchers=load_csvs.all_voucher_df.copy(),
        original_voucher_ivs=load_csvs.original_voucher_iv_df.copy(),
    )

