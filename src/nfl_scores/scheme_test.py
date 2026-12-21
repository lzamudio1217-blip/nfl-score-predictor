"""Do scheme matchups improve the predictions?

Run with:  python -m nfl_scores.scheme_test   (takes about three minutes)
"""

import pandas as pd

from nfl_scores.data import TRAIN_END, VALID_END, load_games, played, split
from nfl_scores.evaluate import evaluate
from nfl_scores.features import FEATURES, SCHEME_FULL, SCHEME_LIVE, load_features
from nfl_scores.model import NO_MARKET, fit, gain_range, predict
from nfl_scores.scheme import load_scheme_plays


def repeatability() -> None:
    """Compare odd and even weeks of the same season (training years only)."""
    plays = load_scheme_plays()
    plays["season"] = plays["game_id"].str[:4].astype(int)
    plays["half"] = plays["game_id"].str[5:7].astype(int) % 2
    plays = plays[plays["season"] <= TRAIN_END]
    print("Correlation between odd and even weeks (1 = fully consistent, 0 = random)")
    for name, who, column, cut, least in (
        ("defense, man or zone", "defteam", "coverage", 0, 40),
        ("offense, man or zone", "posteam", "coverage", 0, 40),
        ("quarterback, man or zone", "id", "coverage", 0, 40),
        ("receiver, man or zone", "receiver_player_id", "coverage", 0, 12),
        ("offense, blitz or not", "posteam", "blitz", 0, 40),
        ("runner, light box or not", "rusher_player_id", "box", 0, 20),
        ("defense, shotgun or not", "defteam", "alignment", 0, 50),
    ):
        part = plays[plays[column].notna()]
        cells = (part.assign(kind=part[column] > cut)
                 .groupby([who, "season", "half", "kind"])["epa"].agg(["mean", "size"])
                 .unstack("kind"))
        enough = cells["size"].min(axis=1) >= least
        edge = (cells["mean"][False] - cells["mean"][True])[enough].unstack("half").dropna()
        rate = (cells["size"][False] / cells["size"].sum(axis=1))[enough].unstack("half").dropna()
        print(f"  {name:<26} how often {rate.corr().iloc[0, 1]:+.2f}   "
              f"how well {edge.corr().iloc[0, 1]:+.2f}   ({len(edge)} pairs)")


def main() -> None:
    repeatability()
    games = played(load_games())
    _, valid_games, _ = split(games)
    truth = valid_games.set_index("game_id")
    table = load_features(scheme=True)
    table = table[table["points"].notna() & (table["season"] <= VALID_END)]
    train, valid = table[table["season"] <= TRAIN_END], table[table["season"] > TRAIN_END]

    versions = [("in-season scheme data", SCHEME_LIVE), ("all scheme data", SCHEME_FULL)]
    print("\nPoints per team gained by adding scheme (95% range)")
    for kind in ("ridge", "trees"):
        for label, base in (("no betting lines", NO_MARKET), ("all features", FEATURES)):
            before = predict(fit(train, base, kind), valid, base)
            start = evaluate(truth, before)
            print(f"  {kind}, {label}: {start['score_mae']:.3f}, "
                  f"winners {start['winner_pct']:.1f}%")
            for name, extra in versions:
                after = predict(fit(train, base + extra, kind), valid, base + extra)
                show(truth, after, before, f"    + {name}")

    print("\nSame test, retraining before each season so scheme has more history")
    for label, base in (("no betting lines", NO_MARKET), ("all features", FEATURES)):
        runs = {}
        for name, extra in [("before", []), *versions]:
            parts = []
            for season in range(TRAIN_END + 1, VALID_END + 1):
                past, now = table[table["season"] < season], table[table["season"] == season]
                parts.append(predict(fit(past, base + extra, "ridge"), now, base + extra))
            runs[name] = pd.concat(parts)
        print(f"  ridge, {label}: {evaluate(truth, runs['before'])['score_mae']:.3f}")
        for name, _ in versions:
            show(truth, runs[name], runs["before"], f"    + {name}")


def show(truth, after, before, label) -> None:
    gain, low, high = gain_range(truth, after, before)
    score = evaluate(truth, after)
    print(f"{label:<28}{score['score_mae']:.3f}  {gain:+.3f} "
          f"({low:+.3f} to {high:+.3f}), winners {score['winner_pct']:.1f}%")


if __name__ == "__main__":
    main()
