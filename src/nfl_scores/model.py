"""Train models on 1999-2021 and compare them on 2022-2025.

Run with:  python -m nfl_scores.model
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nfl_scores.baselines import betting_line, team_form
from nfl_scores.data import load_games, played, split
from nfl_scores.evaluate import evaluate
from nfl_scores.features import FEATURES, GROUPS, load_features

NO_MARKET = [f for f in FEATURES if f not in GROUPS["market"]]


def season_folds(seasons: pd.Series, first: int = 2010, step: int = 3):
    """Tuning folds inside the training years: fit on the past, score the next 3."""
    for start in range(first, seasons.max() + 1, step):
        yield (np.flatnonzero(seasons < start),
               np.flatnonzero((seasons >= start) & (seasons < start + step)))


def make_model(kind: str):
    if kind == "ridge":
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
        return pipe, {"ridge__alpha": [1, 10, 100, 300, 1000, 3000]}
    trees = HistGradientBoostingRegressor(
        loss="squared_error", min_samples_leaf=100, random_state=0)
    return trees, {
        "learning_rate": [0.03], "max_iter": [100, 200, 300], "max_depth": [2, 3, 4],
        "l2_regularization": [10],
    }


def fit(rows: pd.DataFrame, features: list[str], kind: str):
    model, grid = make_model(kind)
    folds = list(season_folds(rows["season"].reset_index(drop=True)))
    search = GridSearchCV(model, grid, cv=folds, scoring="neg_mean_squared_error")
    return search.fit(rows[features], rows["points"])


def predict(model, rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per game, with predicted home and away points."""
    out = rows[["game_id", "side"]].assign(points=model.predict(rows[features]))
    return out.pivot(index="game_id", columns="side", values="points")


def gain_range(truth, ours, theirs, draws: int = 5000) -> tuple[float, float, float]:
    """Points per team by which `ours` misses less than `theirs`, with a 95% range.

    Resamples games (a bootstrap). If the range includes 0, it may be luck.
    """
    def miss(pred):
        pred = pred.loc[truth.index]
        return ((pred["home"] - truth["home_score"]).abs()
                + (pred["away"] - truth["away_score"]).abs()).to_numpy() / 2

    gain = miss(theirs) - miss(ours)
    rng = np.random.default_rng(0)
    means = gain[rng.integers(0, len(gain), (draws, len(gain)))].mean(axis=1)
    return gain.mean(), *np.percentile(means, [2.5, 97.5])


def main() -> None:
    train_games, valid_games, _ = split(played(load_games()))
    table = load_features()
    train = table[table["game_id"].isin(train_games["game_id"])]
    valid = table[table["game_id"].isin(valid_games["game_id"])]

    all_played = played(load_games())
    ids = all_played["game_id"]
    truth = valid_games.set_index("game_id")
    preds = {
        "Recent team form": team_form(all_played, train_games).set_axis(ids),
        "Betting line": betting_line(all_played).set_axis(ids),
    }
    for kind in ("ridge", "trees"):
        for label, features in (("no betting lines", NO_MARKET), ("all features", FEATURES)):
            search = fit(train, features, kind)
            preds[f"{kind.title()}, {label}"] = predict(search, valid, features)
            print(f"{kind}, {label}: {search.best_params_}")
    board = pd.DataFrame({n: evaluate(truth, p) for n, p in preds.items()}).T
    print("\n" + board.round(2).to_string())

    print("\nIs the gain real? Points better per team (95% range)")
    for ours, theirs in (
        ("Ridge, no betting lines", "Recent team form"),
        ("Ridge, no betting lines", "Betting line"),
        ("Ridge, all features", "Betting line"),
    ):
        gain, low, high = gain_range(truth, preds[ours], preds[theirs])
        print(f"  {ours} vs {theirs}: {gain:+.3f} ({low:+.3f} to {high:+.3f})")

    print("\nWhat the quarterback features add (points better per team)")
    new_qb = valid.groupby("game_id")["new_qb"].max().reindex(truth.index) == 1
    qb_names = GROUPS["quarterback"]
    for label, features in (("no betting lines", NO_MARKET), ("all features", FEATURES)):
        kept = [f for f in features if f not in qb_names]
        before = predict(fit(train, kept, "ridge"), valid, kept)
        after = preds[f"Ridge, {label}"]
        for where, games in (("all games", truth), ("new starter", truth[new_qb]),
                             ("same starters", truth[~new_qb])):
            gain, low, high = gain_range(games, after, before)
            old, new = evaluate(games, before), evaluate(games, after)
            print(f"  {label}, {where} ({len(games)}): {old['score_mae']:.3f} -> "
                  f"{new['score_mae']:.3f}, {gain:+.3f} ({low:+.3f} to {high:+.3f}), "
                  f"winners {old['winner_pct']:.1f}% -> {new['winner_pct']:.1f}%")

    print("\nRidge without betting lines, leaving out one group at a time")
    full = board.loc["Ridge, no betting lines", "score_mae"]
    for group, names in GROUPS.items():
        if group == "market":
            continue
        kept = [f for f in NO_MARKET if f not in names]
        pred = predict(fit(train, kept, "ridge"), valid, kept)
        gain, low, high = gain_range(truth, preds["Ridge, no betting lines"], pred)
        print(f"  without {group:<12}{full + gain:.3f}  "
              f"({gain:+.3f}, range {low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main()
