from __future__ import annotations

import load_csvs

from .types import ModelFit


def fit_svi_model(market_slice, min_implied_vol: float = 0.01) -> ModelFit:
    fitted_df, params = load_csvs.fit_svi_vol_curve(
        market_slice,
        min_implied_vol=min_implied_vol,
    )
    return ModelFit(
        name="svi",
        data=fitted_df,
        fair_price_column="svi_fair_price",
        fair_vol_column="svi_fair_vol",
        params=params,
    )

