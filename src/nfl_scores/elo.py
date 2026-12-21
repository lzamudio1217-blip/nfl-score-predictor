"""Elo: one strength number per team, updated after every game."""

import numpy as np
import pandas as pd

MEAN = 1500.0
K = 20.0            # how far one game moves a rating
HOME_EDGE = 50.0    # Elo points for playing at home
CARRYOVER = 2 / 3   # share of last season's rating kept over the summer


def add_elo(games: pd.DataFrame) -> pd.DataFrame:
    """Pre-game Elo and season-opening Elo for both teams.

    `games` must be in date order. Ratings are written down before the game's
    result is used, so each row only reflects earlier games.
    """
    rating: dict[str, float] = {}
    opening: dict[str, float] = {}
    last_season: dict[str, int] = {}
    rows = []
    for g in games.itertuples():
        for team in (g.home_team, g.away_team):
            if last_season.get(team) != g.season:
                rating[team] = MEAN + CARRYOVER * (rating.get(team, MEAN) - MEAN)
                opening[team] = rating[team]
                last_season[team] = g.season
        home, away = rating[g.home_team], rating[g.away_team]
        rows.append((home, away, opening[g.home_team], opening[g.away_team]))

        if pd.isna(g.home_score):
            continue
        diff = home - away + (HOME_EDGE if g.location == "Home" else 0)
        expected = 1 / (1 + 10 ** (-diff / 400))
        margin = g.home_score - g.away_score
        won = 0.5 if margin == 0 else float(margin > 0)
        # Blowouts count more, but less so when the favorite does it.
        winner_diff = diff if margin >= 0 else -diff
        size = np.log(abs(margin) + 1) * 2.2 / (winner_diff * 0.001 + 2.2)
        change = K * max(size, 0.7) * (won - expected)
        rating[g.home_team] += change
        rating[g.away_team] -= change
    return pd.DataFrame(
        rows, index=games.index,
        columns=["home_elo", "away_elo", "home_elo_open", "away_elo_open"],
    )
