import pandas as pd
import pytest

from nfl_scores.data import clean
from nfl_scores.elo import CARRYOVER, MEAN, add_elo
from nfl_scores.features import FEATURES, build
from nfl_scores.pbp import summarize
from nfl_scores.stadiums import hours_shift, miles

STATS = ["plays", "epa", "success", "pass_plays", "pass_epa", "rush_plays", "rush_epa",
         "run_plays", "yards", "dropbacks", "sack", "third_downs",
         "third_down_converted", "giveaways", "red_zone_trips", "red_zone_tds"]


@pytest.fixture
def games():
    n = 4
    return clean(pd.DataFrame({
        "game_id": [f"g{i}" for i in range(n)],
        "season": [2020, 2020, 2021, 2021], "week": [1, 2, 1, 3], "game_type": "REG",
        "gameday": ["2020-09-13", "2020-09-20", "2021-09-12", "2021-09-26"],
        "home_team": ["KC", "SEA", "KC", "SEA"], "away_team": ["SEA", "KC", "SEA", "KC"],
        "home_score": [30, 20, 24, 17], "away_score": [10, 23, 21, 27],
        "location": "Home", "stadium_id": ["KAN00", "SEA00"] * 2,
        "home_rest": [7, 7, 7, 14], "away_rest": [7, 7, 7, 14],
        "spread_line": [3.0, -1.0, 4.0, -2.0], "total_line": 48.0,
        "roof": "outdoors", "temp": [70.0, 60.0, 90.0, 20.0], "wind": [5.0, 71.0, 0.0, 9.0],
    }))


@pytest.fixture
def totals(games):
    rows = []
    for i, g in enumerate(games.itertuples()):
        for team, opp in ((g.home_team, g.away_team), (g.away_team, g.home_team)):
            rows.append({"game_id": g.game_id, "posteam": team, "defteam": opp,
                         "weather": ["Rain Temp: 70", "20% chance of rain Temp: 60",
                                     "80% chance of rain Temp: 90", "Sunny Temp: 20"][i]}
                        | {s: 10 + i for s in STATS})
    return pd.DataFrame(rows)


def test_no_feature_sees_its_own_or_later_results(games, totals):
    before = build(games, totals)
    games.loc[2:, ["home_score", "away_score"]] = [70, 0]
    late = totals["game_id"].isin(["g2", "g3"])
    totals.loc[late, STATS] = 999
    after = build(games, totals)
    early = before["game_id"].isin(["g0", "g1", "g2"])
    pd.testing.assert_frame_equal(before.loc[early, FEATURES], after.loc[early, FEATURES])


def test_two_rows_per_game_mirror_each_other(games, totals):
    table = build(games, totals)
    assert len(table) == 2 * len(games)
    for col in ("spread", "elo_diff", "margin_diff", "home_field", "rest_diff"):
        assert table.groupby("game_id")[col].sum().abs().max() < 1e-9


def test_elo_carries_over_partially(games):
    elo = add_elo(games)
    assert elo.loc[0, "home_elo"] == MEAN
    assert elo.loc[1, "away_elo"] > MEAN            # KC won the first game
    kc_open = elo.loc[2, "home_elo_open"]
    assert 0 < kc_open - MEAN < CARRYOVER * 100


def test_weather_rules(games, totals):
    table = build(games, totals)
    home = table[table["side"] == "home"].set_index("game_id")
    assert home["precip"].tolist() == [1, 0, 1, 0]
    assert home["wind"].max() == 35
    assert home.loc["g3", "cold"] == 12
    assert home.loc["g2", "hot"] == 5


def test_travel():
    assert 1450 < miles("KAN00", "SEA00") < 1550
    day = pd.Timestamp("2025-10-05")
    assert hours_shift("SEA00", "NYC01", day) == 3
    assert hours_shift("NYC01", "SEA00", day) == -3


def test_summarize_counts():
    base = {"game_id": "g", "posteam": "KC", "defteam": "SEA", "epa": 0.5, "success": 1,
            "play_type": "pass", "pass": 1, "rush": 0, "sack": 0, "yards_gained": 10,
            "third_down_converted": 1, "third_down_failed": 0, "interception": 0,
            "fumble_lost": 0, "two_point_attempt": 0, "fixed_drive": 1,
            "drive_inside20": 1, "fixed_drive_result": "Touchdown", "weather": "Sunny"}
    plays = pd.DataFrame([
        base,
        base | {"play_type": "run", "pass": 0, "rush": 1, "epa": -0.2, "success": 0,
                "fumble_lost": 1, "third_down_converted": 0, "third_down_failed": 1},
        base | {"two_point_attempt": 1},
    ])
    row = summarize(plays).iloc[0]
    assert (row["plays"], row["pass_plays"], row["rush_plays"]) == (2, 1, 1)
    assert (row["third_downs"], row["third_down_converted"], row["giveaways"]) == (2, 1, 1)
    assert (row["red_zone_trips"], row["red_zone_tds"]) == (1, 1)
