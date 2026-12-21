import pandas as pd
import pytest

from nfl_scores.baselines import betting_line, recent_form
from nfl_scores.data import clean, split
from nfl_scores.evaluate import evaluate


@pytest.fixture
def games():
    return clean(pd.DataFrame({
        "game_id": ["g1", "g2", "g3"],
        "season": [2021, 2025, 2026],
        "gameday": ["2021-09-12", "2025-09-07", "2026-09-13"],
        "home_team": ["OAK", "KC", "LV"],
        "away_team": ["KC", "LV", "KC"],
        "home_score": [20, 30, 10],
        "away_score": [10, 14, 40],
        "result": [10, 16, -30],
        "spread_line": [3.0, 7.0, -4.0],
        "total_line": [45.0, 47.0, 44.0],
    }))


def test_relocated_team_and_leaky_columns(games):
    assert games.loc[0, "home_team"] == "LV"
    assert "result" not in games


def test_split_is_by_time(games):
    assert [list(p["game_id"]) for p in split(games)] == [["g1"], ["g2"], ["g3"]]


def test_form_uses_only_earlier_games(games):
    form = recent_form(games)
    assert pd.isna(form.loc[0, "home_scored"])  # no history yet
    assert form.loc[1, "home_scored"] == 10     # KC scored 10 in g1
    assert form.loc[2, "home_scored"] == 17     # LV: mean of 20 and 14

    changed = games.copy()
    changed.loc[2, ["home_score", "away_score"]] = [99, 99]
    pd.testing.assert_frame_equal(form, recent_form(changed))


def test_betting_line_favors_home_when_positive(games):
    line = betting_line(games)
    assert (line.loc[0, "home"], line.loc[0, "away"]) == (24.0, 21.0)


def test_perfect_prediction(games):
    pred = games[["home_score", "away_score"]].set_axis(["home", "away"], axis=1)
    result = evaluate(games, pred)
    assert result["score_mae"] == 0
    assert result["winner_pct"] == result["exact_pct"] == 100
