"""Download the games table and turn it into clean, dated rows.

Run with:  python -m nfl_scores.data
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

GAMES_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
)
RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "games.csv"

# Franchises that moved keep one code, so their history stays connected.
RELOCATED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# Time-based splits. The test seasons stay untouched until the final model.
TRAIN_END = 2021
VALID_END = 2024


def download(path: Path = RAW_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(GAMES_URL, path)
    return path


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    games = raw.copy()
    games["gameday"] = pd.to_datetime(games["gameday"])
    for col in ("home_team", "away_team"):
        games[col] = games[col].replace(RELOCATED)
    # Columns written after kickoff would leak the answer, so only the two
    # scores (our targets) are kept.
    games = games.drop(columns=["result", "total", "overtime"], errors="ignore")
    return games.sort_values(["gameday", "game_id"]).reset_index(drop=True)


def load_games(path: Path = RAW_PATH) -> pd.DataFrame:
    """All games, including future ones (their scores are blank)."""
    if not path.exists():
        download(path)
    return clean(pd.read_csv(path))


def played(games: pd.DataFrame) -> pd.DataFrame:
    return games.dropna(subset=["home_score", "away_score"])


def split(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Past -> train, middle -> validation, newest -> test."""
    season = games["season"]
    return (
        games[season <= TRAIN_END],
        games[(season > TRAIN_END) & (season <= VALID_END)],
        games[season > VALID_END],
    )


if __name__ == "__main__":
    download()
    games = load_games()
    done = played(games)
    print(f"{len(games)} games ({games.season.min()}-{games.season.max()})")
    print(f"{len(done)} played, {len(games) - len(done)} still to come")
    for name, part in zip(("train", "validation", "test"), split(done)):
        print(f"  {name:<11}{len(part):>5} games, {part.season.min()}-{part.season.max()}")
