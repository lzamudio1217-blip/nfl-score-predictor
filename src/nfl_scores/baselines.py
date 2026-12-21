"""Simple predictions that any real model has to beat.

Run with:  python -m nfl_scores.baselines
"""

import pandas as pd

from nfl_scores.data import load_games, played, split
from nfl_scores.evaluate import evaluate


def league_average(games: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Same score for every game: the average from the training seasons."""
    return pd.DataFrame(
        {"home": train["home_score"].mean(), "away": train["away_score"].mean()},
        index=games.index,
    )


def recent_form(games: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Each team's points scored and allowed over its previous `window` games.

    `shift(1)` is what keeps this honest: a game's own score never enters
    the average used to predict it.
    """
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(pd.DataFrame({
            "game": games.index,
            "side": side,
            "gameday": games["gameday"],
            "team": games[f"{side}_team"],
            "scored": games[f"{side}_score"],
            "allowed": games[f"{other}_score"],
        }))
    long = pd.concat(sides).sort_values(["gameday", "game"]).reset_index(drop=True)
    for col in ("scored", "allowed"):
        long[col] = long.groupby("team")[col].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )
    wide = long.pivot(index="game", columns="side", values=["scored", "allowed"])
    wide.columns = [f"{side}_{stat}" for stat, side in wide.columns]
    return wide.rename_axis(None)


def team_form(games: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Average a team's scoring with its opponent's defense, plus home edge."""
    form = recent_form(games)
    edge = (train["home_score"] - train["away_score"]).mean() / 2
    return pd.DataFrame({
        "home": (form["home_scored"] + form["away_allowed"]) / 2 + edge,
        "away": (form["away_scored"] + form["home_allowed"]) / 2 - edge,
    })


def betting_line(games: pd.DataFrame) -> pd.DataFrame:
    """Score implied by the point spread and over/under.

    In this data a positive spread_line means the home team is favored.
    """
    total, spread = games["total_line"], games["spread_line"]
    return pd.DataFrame({"home": (total + spread) / 2, "away": (total - spread) / 2})


def scoreboard() -> pd.DataFrame:
    games = played(load_games())
    train, valid, _ = split(games)
    predictions = {
        "League average": league_average(games, train),
        "Recent team form": team_form(games, train),
        "Betting line": betting_line(games),
    }
    return pd.DataFrame(
        {name: evaluate(valid, pred) for name, pred in predictions.items()}
    ).T


if __name__ == "__main__":
    print(scoreboard().round(2).to_string())
