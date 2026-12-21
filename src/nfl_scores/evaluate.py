"""One scoring function, used for every baseline and model."""

import numpy as np
import pandas as pd


def evaluate(games: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    """`pred` needs `home` and `away` columns, indexed like `games`."""
    pred = pred.loc[games.index]
    if pred[["home", "away"]].isna().any().any():
        raise ValueError("Predictions contain missing values")

    home, away = games["home_score"], games["away_score"]
    margin, pred_margin = home - away, pred["home"] - pred["away"]
    not_tied = margin != 0
    right_winner = np.sign(margin) == np.sign(pred_margin)
    exact = (pred["home"].round() == home) & (pred["away"].round() == away)

    return {
        "score_mae": ((pred["home"] - home).abs().mean()
                      + (pred["away"] - away).abs().mean()) / 2,
        "margin_mae": (pred_margin - margin).abs().mean(),
        "total_mae": (pred["home"] + pred["away"] - home - away).abs().mean(),
        "winner_pct": right_winner[not_tied].mean() * 100,
        "exact_pct": exact.mean() * 100,
    }
