from __future__ import annotations

import load_csvs

from .types import ModelFit


def fit_parabola_model(market_slice, min_implied_vol: float = 0.01) -> ModelFit:
    fitted_df, coefficients = load_csvs.add_fair_vol(
        market_slice,
        min_implied_vol=min_implied_vol,
    )
    return ModelFit(
        name="parabola",
        data=fitted_df,
        fair_price_column="fair_price",
        fair_vol_column="fair_vol",
        params={"coefficients": coefficients.tolist()},
    )

