"""Lock the final models, predict upcoming games, and grade the predictions.

python -m nfl_scores.live lock               train on 1999-2025 and freeze (once)
python -m nfl_scores.live predict 2026 16    save predictions for one week
python -m nfl_scores.live grade 2026         compare saved predictions with results
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nfl_scores.data import VALID_END, load_games, played
from nfl_scores.evaluate import evaluate
from nfl_scores.features import FEATURES, MAX_WIND, load_features
from nfl_scores.model import NO_MARKET, make_model

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "locked.json"
PREDICTIONS = ROOT / "predictions"

# Ridge strengths picked by the 1999-2021 tuning folds.
VERSIONS = {"features_only": (NO_MARKET, 300), "with_lines": (FEATURES, 100)}
PACIFIC = ZoneInfo("America/Los_Angeles")  # PST in winter, PDT in summer
TIME_FORMAT = "%Y-%m-%d %H:%M %Z"
GUST_TO_WIND = 0.5  # rough: a day's peak gust is about twice the usual wind


def lock() -> None:
    """Store the weights as plain numbers, so anyone can check them."""
    if MODEL_PATH.exists():
        raise SystemExit(f"{MODEL_PATH.name} already exists. The model is locked.")
    table = load_features()
    rows = table[(table["season"] <= VALID_END) & table["points"].notna()]
    saved = {"trained_on": f"{rows.season.min()}-{rows.season.max()}",
             "team_games": len(rows), "versions": {}}
    for name, (features, alpha) in VERSIONS.items():
        pipe, _ = make_model("ridge")
        pipe.set_params(ridge__alpha=alpha).fit(rows[features], rows["points"])
        imputer, scaler, ridge = (step for _, step in pipe.steps)
        saved["versions"][name] = {
            "alpha": alpha, "intercept": float(ridge.intercept_),
            "features": {f: {"fill": float(a), "mean": float(b), "scale": float(c),
                             "weight": float(d)}
                         for f, a, b, c, d in zip(features, imputer.statistics_,
                                                  scaler.mean_, scaler.scale_, ridge.coef_)},
        }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    MODEL_PATH.write_text(json.dumps(saved, indent=1) + "\n")
    print(f"Locked on {len(rows) // 2} games, {saved['trained_on']}")


def score(model: dict, rows: pd.DataFrame) -> pd.Series:
    total = pd.Series(model["intercept"], index=rows.index)
    for name, p in model["features"].items():
        total += (rows[name].fillna(p["fill"]) - p["mean"]) / p["scale"] * p["weight"]
    return total


def apply_forecasts(rows: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Replace the unknown weather of upcoming outdoor games with a forecast."""
    f = forecasts.set_index("game_id")
    spread = f["high_f"] - f["low_f"]
    temp = np.where(f["period"] == "day", f["high_f"] - 0.1 * spread, f["low_f"] + 0.5 * spread)
    ready = pd.DataFrame({
        "wind": (f["max_gust_mph"] * GUST_TO_WIND).clip(upper=MAX_WIND),
        "precip": (f["precip_chance"] >= 50).astype(float),
        "cold": np.clip(32 - temp, 0, None), "hot": np.clip(temp - 85, 0, None),
    }, index=f.index)
    rows = rows.copy()
    known = rows["game_id"].isin(ready.index)
    for name in ready:
        rows.loc[known, name] = rows.loc[known, "game_id"].map(ready[name])
    return rows


def kickoffs(games: pd.DataFrame) -> pd.Series:
    """Kickoff in Pacific time. The source lists Eastern time."""
    text = games["gameday"].dt.strftime("%Y-%m-%d") + " " + games["gametime"]
    return pd.to_datetime(text).dt.tz_localize("America/New_York").dt.tz_convert(PACIFIC)


def predict(season: int, week: int) -> pd.DataFrame:
    path = PREDICTIONS / str(season) / f"week_{week:02d}.csv"
    if path.exists():
        raise SystemExit(f"{path.name} already exists. Saved predictions are never changed.")
    now = datetime.now(PACIFIC)
    games = load_games()
    games = games[(games["season"] == season) & (games["week"] == week)
                  & games["home_score"].isna()].copy()
    games["kickoff_pacific"] = kickoffs(games)
    games = games[games["kickoff_pacific"] > now]
    if games.empty:
        raise SystemExit("No games left to predict in that week.")

    table = load_features()
    rows = table[table["game_id"].isin(games["game_id"])]
    forecasts = pd.read_csv(ROOT / "forecasts" / f"{season}.csv")
    rows = apply_forecasts(rows, forecasts)
    if rows["wind"].isna().any():
        raise SystemExit("Missing forecast: " + ", ".join(
            rows.loc[rows["wind"].isna(), "game_id"].unique()))
    missing_line = games.loc[games["spread_line"].isna() | games["total_line"].isna(), "game_id"]
    if len(missing_line):
        raise SystemExit("Missing betting line: " + ", ".join(missing_line))

    out = games[["game_id", "kickoff_pacific", "away_team", "home_team",
                 "away_qb_name", "home_qb_name", "spread_line", "total_line"]].copy()
    out.insert(1, "predicted_at_pacific", now.strftime(TIME_FORMAT))
    out = out.sort_values(["kickoff_pacific", "game_id"])
    out["kickoff_pacific"] = out["kickoff_pacific"].dt.strftime(TIME_FORMAT)
    for name, model in json.loads(MODEL_PATH.read_text())["versions"].items():
        points = rows.assign(p=score(model, rows)).pivot(index="game_id", columns="side", values="p")
        for side in ("away", "home"):
            out[f"{name}_{side}"] = out["game_id"].map(points[side]).round(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def grade(season: int) -> None:
    files = sorted((PREDICTIONS / str(season)).glob("week_*.csv"))
    saved = pd.concat([pd.read_csv(f) for f in files]).set_index("game_id")
    games = played(load_games()).set_index("game_id")
    done = games.loc[games.index.intersection(saved.index)]
    print(f"{len(done)} of {len(saved)} predicted games have been played")
    if done.empty:
        return
    preds = {n: saved[[f"{n}_home", f"{n}_away"]].set_axis(["home", "away"], axis=1)
             for n in VERSIONS}
    line, total = saved["spread_line"], saved["total_line"]
    preds["betting_line"] = pd.DataFrame({"home": (total + line) / 2, "away": (total - line) / 2})
    print(pd.DataFrame({n: evaluate(done, p) for n, p in preds.items()}).T.round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("lock")
    week = commands.add_parser("predict")
    week.add_argument("season", type=int)
    week.add_argument("week", type=int)
    commands.add_parser("grade").add_argument("season", type=int)
    args = parser.parse_args()
    if args.command == "lock":
        lock()
    elif args.command == "predict":
        print(predict(args.season, args.week).to_string(index=False))
    else:
        grade(args.season)


if __name__ == "__main__":
    main()
