import numpy as np
import pandas as pd
import pytest

from nfl_scores.data import clean
from nfl_scores.scheme import FULL, add_scheme, label

TEAMS = ["KC", "SEA", "BUF", "DAL"]


@pytest.fixture
def season():
    """Fake season where KC shreds man coverage, SEA always plays man and
    BUF never does. DAL is average."""
    rng = np.random.default_rng(0)
    games, plays = [], []
    pairs = [(a, b) for a in TEAMS for b in TEAMS if a != b] * 3
    for i, (home, away) in enumerate(pairs):
        gid = f"g{i:02d}"
        games.append({"game_id": gid, "season": 2020, "gameday": f"2020-{9 + i // 28:02d}-{i % 28 + 1:02d}",
                      "home_team": home, "away_team": away, "home_score": 20, "away_score": 17,
                      "home_qb_id": home + "qb", "away_qb_id": away + "qb"})
        for off, dfn in ((home, away), (away, home)):
            man_rate = {"SEA": 1.0, "BUF": 0.0}.get(dfn, 0.5)
            for _ in range(60):
                man = rng.random() < man_rate
                boost = (0.4 if man else -0.4) if off == "KC" else 0
                plays.append({"game_id": gid, "posteam": off, "defteam": dfn,
                              "epa": boost + rng.normal(0, 0.5), "id": off + "qb",
                              "receiver_player_id": off + "wr", "rusher_player_id": None,
                              "is_pass": True, "alignment": 0, "coverage": 0 if man else 1,
                              "blitz": 0.0, "box": np.nan, "personnel": 0.0})
    return clean(pd.DataFrame(games)), pd.DataFrame(plays)


def test_finds_a_planted_matchup(season):
    games, plays = season
    out = add_scheme(games, plays).join(games[["home_team", "away_team"]]).iloc[-12:]
    kc = out[out["home_team"] == "KC"].set_index("away_team")
    for name in ("off_vs_coverage", "qb_vs_coverage", "receivers_vs_coverage"):
        assert kc.loc["SEA", f"home_{name}"] > 0.1    # always man: good for KC
        assert kc.loc["BUF", f"home_{name}"] < -0.1   # never man: bad for KC
    dal = out[(out["home_team"] == "DAL") & (out["away_team"] == "SEA")]
    assert dal["home_off_vs_coverage"].abs().item() < 0.1


def test_scheme_uses_only_earlier_games(season):
    games, plays = season
    before = add_scheme(games, plays)
    late = games["game_id"].iloc[20:]
    plays.loc[plays["game_id"].isin(late), "epa"] = 50.0
    after = add_scheme(games, plays)
    pd.testing.assert_frame_equal(before.iloc[:21], after.iloc[:21])
    assert {f"home_{f}" for f in FULL} <= set(before.columns)


def test_labels():
    base = {"game_id": "g", "posteam": "KC", "defteam": "SEA", "epa": 0.1, "id": "q",
            "receiver_player_id": "r", "rusher_player_id": None, "pass": 1, "shotgun": 1,
            "defense_man_zone_type": "MAN_COVERAGE", "defense_coverage_type": "COVER_1",
            "number_of_pass_rushers": 5, "defenders_in_box": 6,
            "offense_personnel": "1 RB, 1 TE, 3 WR"}
    out = label(pd.DataFrame([
        base,
        base | {"defense_man_zone_type": "ZONE_COVERAGE", "defense_coverage_type": "COVER_2",
                "number_of_pass_rushers": 4, "shotgun": 0,
                "offense_personnel": "1 C, 2 G, 1 QB, 1 RB, 2 T, 2 TE, 2 WR"},
        base | {"pass": 0, "defenders_in_box": 8},
    ]))
    assert out["coverage"].iloc[:2].tolist() == [0, 2] and pd.isna(out["coverage"].iloc[2])
    assert out["blitz"].iloc[:2].tolist() == [1, 0]
    assert out["personnel"].tolist() == [0, 1, 0]
    assert out["box"].iloc[2] == 2 and pd.isna(out["box"].iloc[0])
    assert out["alignment"].tolist() == [0, 1, 0]
