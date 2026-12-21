"""Quarterback ratings that follow the player, not the team."""

import numpy as np
import pandas as pd

# Chosen with folds inside 1999-2021. Nearby values score almost the same.
HALF_LIFE = 32       # the QB's own games until a result counts half as much
PRIOR_DROPBACKS = 400  # how many typical-newcomer dropbacks everyone starts with
PRIOR_EPA = -0.07    # EPA per dropback of newcomers in the training seasons
TEAM_HALF_LIFE = 8   # same memory as the team's own passing averages


def add_quarterbacks(
    games: pd.DataFrame, qb_games: pd.DataFrame, half_life: float = HALF_LIFE,
    prior_dropbacks: float = PRIOR_DROPBACKS, prior_epa: float = PRIOR_EPA,
) -> pd.DataFrame:
    """Rating of each starter, and how it compares to the team's recent starters.

    `games` must be in date order. As with Elo, ratings are written down
    before the game's plays are added.
    """
    keep = 0.5 ** (1 / half_life)
    team_keep = 0.5 ** (1 / TEAM_HALF_LIFE)
    epa: dict[str, float] = {}
    count: dict[str, float] = {}
    recent: dict[str, float] = {}        # team -> usual starter rating
    last_starter: dict[str, str] = {}
    appearances = {
        game_id: list(zip(part["qb_id"], part["dropbacks"], part["epa"]))
        for game_id, part in qb_games.groupby("game_id")
    }

    def rating(qb: str) -> float:
        return ((epa.get(qb, 0.0) + prior_dropbacks * prior_epa)
                / (count.get(qb, 0.0) + prior_dropbacks))

    rows = []
    for g in games.itertuples():
        row = []
        for team, listed in ((g.home_team, g.home_qb_id), (g.away_team, g.away_qb_id)):
            # Starter not announced yet: assume the last one keeps the job.
            qb = last_starter.get(team) if pd.isna(listed) else listed
            now = rating(qb)
            row += [now, now - recent.get(team, now),
                    float(qb != last_starter.get(team, qb))]
            if not pd.isna(g.home_score):
                recent[team] = team_keep * recent.get(team, now) + (1 - team_keep) * now
                last_starter[team] = qb
        rows.append(row)
        if pd.isna(g.home_score):
            continue
        for qb, dropbacks, total in appearances.get(g.game_id, []):
            epa[qb] = keep * epa.get(qb, 0.0) + total
            count[qb] = keep * count.get(qb, 0.0) + dropbacks
    return pd.DataFrame(np.array(rows), index=games.index, columns=[
        "home_qb", "home_qb_change", "home_new_qb",
        "away_qb", "away_qb_change", "away_new_qb",
    ])
