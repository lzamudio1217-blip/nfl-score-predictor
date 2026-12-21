"""Turn play-by-play into raw totals per team and per passer, for each game.

Run with:  python -m nfl_scores.pbp
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from nfl_scores.data import RAW_PATH, load_games

PBP_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
    "play_by_play_{season}.parquet"
)
PBP_DIR = RAW_PATH.parent / "pbp"
TEAM_GAMES_PATH = RAW_PATH.parents[1] / "processed" / "team_games.parquet"
QB_GAMES_PATH = TEAM_GAMES_PATH.with_name("qb_games.parquet")

COLUMNS = [
    "game_id", "posteam", "defteam", "epa", "success", "play_type", "pass", "rush",
    "sack", "yards_gained", "third_down_converted", "third_down_failed",
    "interception", "fumble_lost", "two_point_attempt", "fixed_drive",
    "drive_inside20", "fixed_drive_result", "weather", "id",
]


def download(seasons, refresh=()) -> None:
    PBP_DIR.mkdir(parents=True, exist_ok=True)
    for season in seasons:
        path = PBP_DIR / f"{season}.parquet"
        if season in refresh or not path.exists():
            urlretrieve(PBP_URL.format(season=season), path)


def real_snaps(plays: pd.DataFrame) -> pd.DataFrame:
    """Passes and runs, without two-point tries."""
    return plays[
        plays["posteam"].notna() & (plays["posteam"] != "")
        & ((plays["pass"] == 1) | (plays["rush"] == 1))
        & plays["epa"].notna()
        & (plays["two_point_attempt"] != 1)
    ].copy()


def summarize_passers(plays: pd.DataFrame) -> pd.DataFrame:
    """Dropbacks (passes, sacks, scrambles) and their EPA for each passer."""
    dropbacks = real_snaps(plays)
    dropbacks = dropbacks[dropbacks["pass"] == 1]
    table = dropbacks.groupby(["game_id", "id"])["epa"].agg(dropbacks="size", epa="sum")
    return table.reset_index().rename(columns={"id": "qb_id"})


def summarize(plays: pd.DataFrame) -> pd.DataFrame:
    """Count what each offense did. Totals, not rates: rates come later."""
    plays = plays[plays["posteam"].notna() & (plays["posteam"] != "")]
    keys = ["game_id", "posteam", "defteam"]

    snaps = real_snaps(plays)
    is_pass = snaps["pass"] == 1
    counted = snaps["play_type"] != "no_play"  # wiped out by a penalty
    snaps["plays"] = 1
    snaps["pass_plays"] = is_pass.astype(int)
    snaps["rush_plays"] = (~is_pass).astype(int)
    snaps["pass_epa"] = snaps["epa"].where(is_pass, 0)
    snaps["rush_epa"] = snaps["epa"].where(~is_pass, 0)
    snaps["run_plays"] = counted.astype(int)
    snaps["dropbacks"] = (is_pass & counted).astype(int)
    snaps["yards"] = snaps["yards_gained"].where(counted, 0)
    snaps["third_downs"] = snaps["third_down_converted"] + snaps["third_down_failed"]
    snaps["giveaways"] = snaps["interception"] + snaps["fumble_lost"]
    totals = snaps.groupby(keys)[[
        "plays", "epa", "success", "pass_plays", "pass_epa", "rush_plays", "rush_epa",
        "run_plays", "yards", "dropbacks", "sack", "third_downs",
        "third_down_converted", "giveaways",
    ]].sum()

    drives = plays.drop_duplicates(["game_id", "posteam", "fixed_drive"])
    trips = drives[drives["drive_inside20"] == 1]
    trips = trips.assign(red_zone_tds=trips["fixed_drive_result"] == "Touchdown")
    red_zone = trips.groupby(keys)["red_zone_tds"].agg(
        red_zone_trips="size", red_zone_tds="sum"
    )
    totals = totals.join(red_zone)
    totals[["red_zone_trips", "red_zone_tds"]] = (
        totals[["red_zone_trips", "red_zone_tds"]].fillna(0)
    )
    weather = plays.groupby("game_id")["weather"].first()
    return totals.reset_index().merge(weather, on="game_id", how="left")


def build(seasons) -> tuple[pd.DataFrame, pd.DataFrame]:
    teams, passers = [], []
    for season in seasons:
        plays = pd.read_parquet(PBP_DIR / f"{season}.parquet", columns=COLUMNS)
        teams.append(summarize(plays))
        passers.append(summarize_passers(plays))
    team_games = pd.concat(teams, ignore_index=True)
    qb_games = pd.concat(passers, ignore_index=True)
    TEAM_GAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    team_games.to_parquet(TEAM_GAMES_PATH)
    qb_games.to_parquet(QB_GAMES_PATH)
    return team_games, qb_games


def load_team_games() -> pd.DataFrame:
    if not TEAM_GAMES_PATH.exists():
        main()
    return pd.read_parquet(TEAM_GAMES_PATH)


def load_qb_games() -> pd.DataFrame:
    if not QB_GAMES_PATH.exists():
        main()
    return pd.read_parquet(QB_GAMES_PATH)


def main() -> None:
    seasons = sorted(load_games()["season"].unique())
    download(seasons, refresh=seasons[-1:])
    table, qb_games = build(seasons)
    print(f"{len(table)} team-games from {table.game_id.nunique()} games, "
          f"{qb_games.qb_id.nunique()} passers")


if __name__ == "__main__":
    main()
