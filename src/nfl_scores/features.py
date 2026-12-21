"""Build the model's input table: two rows per game, one per team.

Each row asks "how many points will `team` score against `opponent`?", so it
pairs the team's offense with the opponent's defense.

Run with:  python -m nfl_scores.features
"""

import numpy as np
import pandas as pd

from nfl_scores.data import load_games
from nfl_scores.elo import add_elo
from nfl_scores.pbp import TEAM_GAMES_PATH, load_qb_games, load_team_games
from nfl_scores.quarterback import add_quarterbacks
from nfl_scores.scheme import FULL, LIVE, add_scheme, load_scheme_plays
from nfl_scores.stadiums import VENUE_FIXES, hours_shift, miles

HALF_LIFE = 8            # games until a result counts half as much
MAX_WIND = 35            # mph; higher readings are gusts or typos
TURNOVER_HALF_LIFE = 20  # turnovers are mostly luck, so smooth them harder

# rate: (numerator, denominator) in the per-game totals
RATES = {
    "epa": ("epa", "plays"),
    "pass_epa": ("pass_epa", "pass_plays"),
    "rush_epa": ("rush_epa", "rush_plays"),
    "success": ("success", "plays"),
    "ypp": ("yards", "run_plays"),
    "third_down": ("third_down_converted", "third_downs"),
    "red_zone": ("red_zone_tds", "red_zone_trips"),
    "sack": ("sack", "dropbacks"),
}

GROUPS = {
    "market": ["spread", "total"],
    "elo": ["elo_diff", "elo_open_diff"],
    "epa": ["off_epa", "opp_def_epa", "off_pass_epa", "opp_def_pass_epa",
            "off_rush_epa", "opp_def_rush_epa", "off_success", "opp_def_success"],
    "quarterback": ["qb_rating", "qb_change", "opp_qb_rating", "opp_qb_change"],
    "scoring": ["margin_diff", "points_for", "opp_points_allowed"],
    "efficiency": ["net_ypp_diff", "net_third_down_diff", "off_red_zone",
                   "opp_def_red_zone", "net_sack_diff", "net_turnover_diff"],
    "situation": ["home_field", "rest_diff", "off_bye", "opp_off_bye",
                  "travel_miles", "opp_travel_miles", "tz_shift"],
    "weather": ["wind", "precip", "cold", "hot"],
}
FEATURES = [name for names in GROUPS.values() for name in names]
# Tested in scheme_test.py and left out of the models: they did not help.
SCHEME_LIVE, SCHEME_FULL = LIVE, FULL


def team_log(games: pd.DataFrame, totals: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game: what its offense did and its defense allowed."""
    stats = [c for c in totals.columns
             if c not in ("game_id", "posteam", "defteam", "weather")]
    offense = totals.rename(columns={"posteam": "team"} | {s: f"off_{s}" for s in stats})
    defense = totals.rename(columns={"defteam": "team"} | {s: f"def_{s}" for s in stats})
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(pd.DataFrame({
            "game_id": games["game_id"], "gameday": games["gameday"], "side": side,
            "team": games[f"{side}_team"],
            "scored": games[f"{side}_score"], "allowed": games[f"{other}_score"],
        }))
    log = pd.concat(sides)
    keys = ["game_id", "team"]
    log = log.merge(offense[keys + [f"off_{s}" for s in stats]], on=keys, how="left")
    log = log.merge(defense[keys + [f"def_{s}" for s in stats]], on=keys, how="left")
    return log.sort_values(["team", "gameday"]).reset_index(drop=True)


def pregame_form(log: pd.DataFrame) -> pd.DataFrame:
    """Weighted averages of earlier games only (`shift(1)` drops the current one)."""
    def smooth(col: str, half_life: int = HALF_LIFE) -> pd.Series:
        return log.groupby("team")[col].transform(
            lambda s: s.shift(1).ewm(halflife=half_life, ignore_na=True).mean()
        )

    form = log[["game_id", "side"]].copy()
    for rate, (top, bottom) in RATES.items():
        for unit in ("off", "def"):
            form[f"{unit}_{rate}"] = smooth(f"{unit}_{top}") / smooth(f"{unit}_{bottom}")
    form["points_for"] = smooth("scored")
    form["points_allowed"] = smooth("allowed")
    form["margin"] = form["points_for"] - form["points_allowed"]
    form["net_ypp"] = form["off_ypp"] - form["def_ypp"]
    form["net_third_down"] = form["off_third_down"] - form["def_third_down"]
    form["net_sack"] = form["def_sack"] - form["off_sack"]
    form["net_turnover"] = (smooth("def_giveaways", TURNOVER_HALF_LIFE)
                            - smooth("off_giveaways", TURNOVER_HALF_LIFE))
    return form


def travel(games: pd.DataFrame) -> pd.DataFrame:
    """Miles and clock change from each team's home base to the venue."""
    home_games = games[games["location"] == "Home"]
    base = home_games.groupby(["season", "home_team"])["stadium_id"].agg(
        lambda s: s.mode().iloc[0]
    )
    venue = games["game_id"].map(VENUE_FIXES).fillna(games["stadium_id"])
    rows = []
    for g in games.assign(venue=venue).itertuples():
        row = []
        for team in (g.home_team, g.away_team):
            start = base[(g.season, team)]
            # A "Home" game is no trip, even at a temporary stadium.
            stays = team == g.home_team and g.location == "Home"
            row += [0.0, 0.0] if stays else [
                miles(start, g.venue), hours_shift(start, g.venue, g.gameday)
            ]
        rows.append(row)
    return pd.DataFrame(rows, index=games.index,
                        columns=["home_miles", "home_tz", "away_miles", "away_tz"])


def weather(games: pd.DataFrame, reports: pd.Series) -> pd.DataFrame:
    """Wind, rain or snow, and extreme temperature. Indoor games are calm."""
    text = games["game_id"].map(reports).astype("string")
    temp = games["temp"].fillna(
        pd.to_numeric(text.str.extract(r"Temp:\s*(-?\d+)")[0], errors="coerce"))
    wind = games["wind"].fillna(
        pd.to_numeric(text.str.extract(r"Wind:\D*(\d+)")[0], errors="coerce"))
    wind = wind.mask(wind.isna() & text.str.contains(r"Wind:\s*calm", case=False, na=False), 0)
    sky = text.str.split("Temp:").str[0].str.lower()
    # "80% chance of rain" counts as wet. "20% chance" or "no rain" does not.
    likely = pd.to_numeric(sky.str.extract(r"(\d+)\s*%")[0], errors="coerce") >= 50
    certain = sky.str.replace(
        r"[^.,;]*(?:chance|no |possib|threat)[^.,;]*", "", regex=True)
    wet_words = r"\b(?:rain|snow|shower|drizzl|sleet|flurr|storm)"
    wet = (certain.str.contains(wet_words, na=False)
           | (likely & sky.str.contains(wet_words, na=False)))
    precip = wet.astype(float).mask(text.isna() | (sky.fillna("").str.strip() == ""))

    # Upcoming retractable-roof games have no roof status yet: assume closed.
    indoors = games["roof"].isin(["dome", "closed"]) | games["roof"].isna()
    out = pd.DataFrame({
        "wind": wind.clip(upper=MAX_WIND),
        "precip": precip,
        "cold": (32 - temp).clip(lower=0),  # degrees below freezing
        "hot": (temp - 85).clip(lower=0),   # degrees above 85
    })
    return out.mask(indoors, 0.0)


def build(
    games: pd.DataFrame, totals: pd.DataFrame, qb_games: pd.DataFrame,
    scheme_plays: pd.DataFrame | None = None, **qb_settings
) -> pd.DataFrame:
    form = pregame_form(team_log(games, totals))
    form = {side: part.set_index("game_id").drop(columns="side")
            for side, part in form.groupby("side")}
    reports = totals.drop_duplicates("game_id").set_index("game_id")["weather"]
    elo, trips, sky = add_elo(games), travel(games), weather(games, reports)
    qbs = add_quarterbacks(games, qb_games, **qb_settings)
    scheme = None if scheme_plays is None else add_scheme(games, scheme_plays)
    # The schedule counts week 1 as 7 days' rest, so openers are not byes.
    bye = {s: (games[f"{s}_rest"] >= 13).astype(int) for s in ("home", "away")}

    rows = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        us = form[side].loc[games["game_id"]].set_index(games.index)
        them = form[other].loc[games["game_id"]].set_index(games.index)
        row = games[["game_id", "season", "week", "game_type", "gameday"]].copy()
        row["side"] = side
        row["team"], row["opponent"] = games[f"{side}_team"], games[f"{other}_team"]
        row["points"] = games[f"{side}_score"]

        row["spread"] = sign * games["spread_line"]
        row["total"] = games["total_line"]
        row["elo_diff"] = elo[f"{side}_elo"] - elo[f"{other}_elo"]
        row["elo_open_diff"] = elo[f"{side}_elo_open"] - elo[f"{other}_elo_open"]
        for rate in ("epa", "pass_epa", "rush_epa", "success", "red_zone"):
            row[f"off_{rate}"] = us[f"off_{rate}"]
            row[f"opp_def_{rate}"] = them[f"def_{rate}"]
        row["qb_rating"], row["opp_qb_rating"] = qbs[f"{side}_qb"], qbs[f"{other}_qb"]
        row["qb_change"] = qbs[f"{side}_qb_change"]
        row["opp_qb_change"] = qbs[f"{other}_qb_change"]
        row["new_qb"] = qbs[f"{side}_new_qb"]  # for analysis, not a model input
        row["points_for"] = us["points_for"]
        row["opp_points_allowed"] = them["points_allowed"]
        for name in ("margin", "net_ypp", "net_third_down", "net_sack", "net_turnover"):
            row[f"{name}_diff"] = us[name] - them[name]

        row["home_field"] = np.where(games["location"] == "Home", sign, 0)
        row["rest_diff"] = games[f"{side}_rest"] - games[f"{other}_rest"]
        row["off_bye"], row["opp_off_bye"] = bye[side], bye[other]
        row["travel_miles"] = trips[f"{side}_miles"]
        row["opp_travel_miles"] = trips[f"{other}_miles"]
        row["tz_shift"] = trips[f"{side}_tz"]
        if scheme is not None:
            for name in SCHEME_FULL:
                # No charting yet means no known edge.
                row[name] = scheme[f"{side}_{name}"].fillna(0)
        rows.append(row.join(sky))
    return pd.concat(rows, ignore_index=True)


def load_features(scheme: bool = False) -> pd.DataFrame:
    """`scheme=True` adds the scheme matchups, which takes about a minute."""
    plays = load_scheme_plays() if scheme else None
    return build(load_games(), load_team_games(), load_qb_games(), plays)


if __name__ == "__main__":
    table = load_features()
    path = TEAM_GAMES_PATH.with_name("features.parquet")
    table.to_parquet(path)
    print(f"{len(table)} rows, {len(FEATURES)} model inputs")
    print("\nMissing values (%), where any:")
    missing = table[table.points.notna()][FEATURES].isna().mean() * 100
    print(missing[missing > 0].round(1).to_string())
