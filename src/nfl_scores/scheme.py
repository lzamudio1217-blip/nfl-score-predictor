"""Scheme matchups: how each offense, and its players, fare against the kind of
defense they are about to face.

For every split (such as man or zone coverage) we track two things:
  * usage:  how often a team lines up that way
  * edge:   how much better or worse someone does against it than they usually do
A matchup feature is the opponent's usage multiplied by the edge, added up.

Run with:  python -m nfl_scores.scheme
"""

from collections import defaultdict
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from nfl_scores.data import RAW_PATH, load_games
from nfl_scores.pbp import PBP_DIR, TEAM_GAMES_PATH, real_snaps

BASE = "https://github.com/nflverse/nflverse-data/releases/download"
PARTICIPATION_URL = BASE + "/pbp_participation/pbp_participation_{season}.parquet"
FTN_URL = BASE + "/ftn_charting/ftn_charting_{season}.parquet"
FIRST_SEASON = 2016
PLAYS_PATH = TEAM_GAMES_PATH.with_name("scheme_plays.parquet")

TEAM_HALF_LIFE = 16    # games
SHARE_HALF_LIFE = 3    # games; who is getting the ball lately
PRIOR = {"team": 200, "qb": 200, "player": 100}  # plays of "no edge" to start with

SPLITS = {
    "coverage": ["man", "one_high_zone", "two_high_zone"],
    "blitz": ["four_or_fewer", "five_plus"],
    "box": ["light", "seven", "heavy"],
    "alignment": ["shotgun", "under_center"],
    "personnel": ["three_wr", "two_te", "other"],
}
# Usable during a season. Coverage and personnel come out only after it ends.
LIVE = ["off_vs_blitz", "run_vs_box", "rushers_vs_box", "def_vs_alignment",
        "blitz_rate_faced", "shotgun_rate", "rushers_quality"]
FULL = LIVE + ["man_rate_faced", "three_wr_rate", "receivers_quality",
               "off_vs_coverage", "qb_vs_coverage", "receivers_vs_coverage",
               "def_vs_personnel", "league_clash"]


def fetch(url: str, folder: str, season: int, refresh: bool = False):
    path = RAW_PATH.parent / folder / f"{season}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if refresh or not path.exists():
        urlretrieve(url.format(season=season), path)
    return path


def label(plays: pd.DataFrame) -> pd.DataFrame:
    """Turn charting columns into one code per split (missing stays missing)."""
    is_pass = plays["pass"] == 1
    out = plays[["game_id", "posteam", "defteam", "epa", "id",
                 "receiver_player_id", "rusher_player_id"]].copy()
    out["is_pass"] = is_pass
    out["alignment"] = np.where(plays["shotgun"] == 1, 0, 1)

    man = plays["defense_man_zone_type"].map({"MAN_COVERAGE": True, "ZONE_COVERAGE": False})
    shell = plays["defense_coverage_type"]
    coverage = pd.Series(np.nan, index=plays.index)
    coverage[man == True] = 0  # noqa: E712
    coverage[(man == False) & (shell == "COVER_3")] = 1  # noqa: E712
    coverage[(man == False) & shell.isin(["COVER_2", "COVER_4", "COVER_6", "COVER_9"])] = 2  # noqa: E712
    out["coverage"] = coverage.where(is_pass)

    rushers = plays["number_of_pass_rushers"]
    out["blitz"] = (rushers >= 5).astype(float).where(is_pass & (rushers > 0))
    box = plays["defenders_in_box"]
    out["box"] = pd.Series(np.select([box <= 6, box == 7], [0.0, 1.0], 2.0),
                           index=plays.index).where(~is_pass & (box > 0))

    people = plays["offense_personnel"].astype("string")
    counts = {p: pd.to_numeric(people.str.extract(rf"(\d+) {p}")[0]).astype("float64")
              for p in ("WR", "TE")}
    out["personnel"] = pd.Series(
        np.select([counts["WR"] >= 3, counts["TE"] >= 2], [0.0, 1.0], 2.0), index=plays.index
    ).where(counts["WR"].notna() | counts["TE"].notna())
    return out


def load_plays(season: int, current: bool) -> pd.DataFrame:
    plays = real_snaps(pd.read_parquet(PBP_DIR / f"{season}.parquet", columns=[
        "game_id", "play_id", "posteam", "defteam", "epa", "pass", "rush", "shotgun",
        "two_point_attempt", "id", "receiver_player_id", "rusher_player_id"]))
    charted = ["offense_personnel", "defenders_in_box", "number_of_pass_rushers",
               "defense_man_zone_type", "defense_coverage_type"]
    if current:
        extra = pd.read_parquet(fetch(FTN_URL, "ftn", season, refresh=True)).rename(columns={
            "nflverse_game_id": "game_id", "nflverse_play_id": "play_id",
            "n_defense_box": "defenders_in_box", "n_pass_rushers": "number_of_pass_rushers"})
    else:
        extra = pd.read_parquet(fetch(PARTICIPATION_URL, "participation", season)).rename(
            columns={"nflverse_game_id": "game_id"})
    extra = extra.reindex(columns=["game_id", "play_id", *charted])
    extra = extra.drop_duplicates(["game_id", "play_id"])
    return label(plays.merge(extra, on=["game_id", "play_id"], how="left"))


def build_plays() -> pd.DataFrame:
    newest = load_games()["season"].max()
    table = pd.concat([load_plays(s, current=s == newest)
                       for s in range(FIRST_SEASON, newest + 1)], ignore_index=True)
    table.to_parquet(PLAYS_PATH)
    return table


def load_scheme_plays() -> pd.DataFrame:
    return pd.read_parquet(PLAYS_PATH) if PLAYS_PATH.exists() else build_plays()


class Splits:
    """Decaying play counts and EPA per split, for teams or players."""

    def __init__(self, size: int, prior: float, half_life: float = TEAM_HALF_LIFE):
        self.keep, self.prior = 0.5 ** (1 / half_life), prior
        self.data = defaultdict(lambda: np.zeros((2, size)))  # counts, EPA

    def add(self, key, counts, epa) -> None:
        self.data[key] = self.data[key] * self.keep + np.array([counts, epa])

    def usage(self, key):
        counts = self.data[key][0]
        return counts / counts.sum() if counts.sum() > 0 else None

    def edge(self, key, league):
        """EPA versus each split, relative to the league and to their own norm."""
        counts, epa = self.data[key]
        above = epa - counts * league
        overall = above.sum() / max(counts.sum(), 1e-9)  # so the edges cancel out
        return (above - counts * overall) / (counts + self.prior)

    def quality(self, key, league) -> float:
        """Overall EPA per play above the league, whatever the scheme."""
        counts, epa = self.data[key]
        return float((epa - counts * league).sum() / (counts.sum() + self.prior))


def add_scheme(games: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """Matchup features for each side. Read before the game, updated after it."""
    sizes = {name: len(kinds) for name, kinds in SPLITS.items()}
    off = {s: Splits(n, PRIOR["team"]) for s, n in sizes.items()}
    dfn = {s: Splits(n, PRIOR["team"]) for s, n in sizes.items()}
    qbs = Splits(sizes["coverage"], PRIOR["qb"], half_life=32)
    receivers = Splits(sizes["coverage"], PRIOR["player"])
    rushers = Splits(sizes["box"], PRIOR["player"])
    league = {s: np.zeros((2, n)) for s, n in sizes.items()}
    clash = np.zeros((2, sizes["personnel"], sizes["coverage"]))
    shares = {"targets": defaultdict(dict), "carries": defaultdict(dict)}
    share_keep, league_keep = 0.5 ** (1 / SHARE_HALF_LIFE), 0.999
    by_game = dict(tuple(plays.groupby("game_id")))
    last_starter: dict[str, str] = {}

    def average(split: str):
        counts, epa = league[split]
        return np.divide(epa, counts, out=np.zeros_like(epa), where=counts > 0)

    def meet(usage, edge) -> float:
        return np.nan if usage is None else float(usage @ edge)

    def habit(splits: dict, split: str, team: str, code: int) -> float:
        """How much more often than the league a team uses one look."""
        usage, normal = splits[split].usage(team), league[split][0]
        return np.nan if usage is None else float(usage[code] - normal[code] / normal.sum())

    def talent(kind: str, team: str, splits: Splits, split: str) -> float:
        load = shares[kind][team]
        total = sum(load.values())
        return np.nan if total == 0 else sum(
            w * splits.quality(p, average(split)) for p, w in load.items()) / total

    def group(kind: str, team: str, splits: Splits, split: str, usage) -> float:
        """Ball carriers or receivers, weighted by their recent workload."""
        load = shares[kind][team]
        total = sum(load.values())
        if usage is None or total == 0:
            return np.nan
        return sum(w * (usage @ splits.edge(p, average(split))) for p, w in load.items()) / total

    def preview(team: str, opp: str, qb) -> dict:
        cover, box = dfn["coverage"].usage(opp), dfn["box"].usage(opp)
        out = {
            "off_vs_coverage": meet(cover, off["coverage"].edge(team, average("coverage"))),
            "off_vs_blitz": meet(dfn["blitz"].usage(opp), off["blitz"].edge(team, average("blitz"))),
            "run_vs_box": meet(box, off["box"].edge(team, average("box"))),
            "def_vs_alignment": meet(off["alignment"].usage(team),
                                     dfn["alignment"].edge(opp, average("alignment"))),
            "def_vs_personnel": meet(off["personnel"].usage(team),
                                     dfn["personnel"].edge(opp, average("personnel"))),
            "qb_vs_coverage": meet(cover, qbs.edge(qb, average("coverage"))),
            "receivers_vs_coverage": group("targets", team, receivers, "coverage", cover),
            "rushers_vs_box": group("carries", team, rushers, "box", box),
            "blitz_rate_faced": habit(dfn, "blitz", opp, 1),
            "man_rate_faced": habit(dfn, "coverage", opp, 0),
            "shotgun_rate": habit(off, "alignment", team, 0),
            "three_wr_rate": habit(off, "personnel", team, 0),
            "receivers_quality": talent("targets", team, receivers, "coverage"),
            "rushers_quality": talent("carries", team, rushers, "box"),
        }
        sets = off["personnel"].usage(team)
        if sets is None or cover is None:
            out["league_clash"] = np.nan
        else:
            means = np.divide(clash[1], clash[0], out=np.zeros_like(clash[1]), where=clash[0] > 0)
            row, col = clash[0].sum(1), clash[0].sum(0)
            total = clash[0].sum()
            # Keep only the pairing effect: remove each side's own average.
            pairing = (means - (clash[1].sum(1) / np.maximum(row, 1))[:, None]
                       - clash[1].sum(0) / np.maximum(col, 1) + clash[1].sum() / max(total, 1))
            out["league_clash"] = float(sets @ pairing @ cover)
        return out

    def tally(part, split):
        part = part[part[split].notna()]
        codes = part[split].to_numpy(int)
        n = sizes[split]
        return np.bincount(codes, minlength=n), np.bincount(codes, part["epa"], minlength=n)

    def learn(part: pd.DataFrame, team: str, opp: str) -> None:
        for split in SPLITS:
            counts, epa = tally(part, split)
            if counts.sum() == 0:
                continue
            off[split].add(team, counts, epa)
            dfn[split].add(opp, counts, epa)
            league[split] = league[split] * league_keep + np.array([counts, epa])
        for who, splits, split in (("id", qbs, "coverage"),
                                   ("receiver_player_id", receivers, "coverage"),
                                   ("rusher_player_id", rushers, "box")):
            for player, rows in part[part[split].notna()].groupby(who):
                splits.add(player, *tally(rows, split))
        both = part[part["coverage"].notna() & part["personnel"].notna()]
        cells = both["personnel"].to_numpy(int) * 3 + both["coverage"].to_numpy(int)
        clash[:] = clash * league_keep + np.stack([
            np.bincount(cells, minlength=9), np.bincount(cells, both["epa"], minlength=9)
        ]).reshape(2, 3, 3)
        for kind, who, rows in (("targets", "receiver_player_id", part[part["is_pass"]]),
                                ("carries", "rusher_player_id", part[~part["is_pass"]])):
            new = rows[who].value_counts()
            old = {p: w * share_keep for p, w in shares[kind][team].items() if w > 0.25}
            shares[kind][team] = {p: old.get(p, 0) + new.get(p, 0) for p in {*old, *new.index}}
            for player in new.index:  # a traded player leaves his old team's list
                for other in shares[kind]:
                    if other != team:
                        shares[kind][other].pop(player, None)

    rows = []
    for g in games.itertuples():
        row = {}
        for side, team, opp, listed in (("home", g.home_team, g.away_team, g.home_qb_id),
                                        ("away", g.away_team, g.home_team, g.away_qb_id)):
            qb = last_starter.get(team) if pd.isna(listed) else listed
            row |= {f"{side}_{k}": v for k, v in preview(team, opp, qb).items()}
            if not pd.isna(g.home_score):
                last_starter[team] = qb
        rows.append(row)
        if not pd.isna(g.home_score) and g.game_id in by_game:
            for team, part in by_game[g.game_id].groupby("posteam"):
                opp = g.away_team if team == g.home_team else g.home_team
                learn(part, team, opp)
    return pd.DataFrame(rows, index=games.index)


if __name__ == "__main__":
    table = build_plays()
    print(f"{len(table)} plays since {FIRST_SEASON}")
    print((table.assign(season=table.game_id.str[:4]).groupby("season")[list(SPLITS)]
           .agg(lambda s: s.notna().mean() * 100)).round(0).to_string())
