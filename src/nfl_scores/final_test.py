"""The one-time test: locked models on 2026 games played before going live.

Run with:  python -m nfl_scores.final_test
"""

import json

import pandas as pd

from nfl_scores.baselines import betting_line, league_average, team_form
from nfl_scores.data import load_games, played, split
from nfl_scores.evaluate import evaluate
from nfl_scores.features import load_features
from nfl_scores.live import MODEL_PATH, ROOT, score
from nfl_scores.model import gain_range

LIVE_FROM = "2026-12-21"  # later games are graded from saved predictions
RESULT_PATH = ROOT / "results" / "2026_test.txt"


def main() -> None:
    if RESULT_PATH.exists():
        raise SystemExit(f"Already run. See {RESULT_PATH.name}.")
    games = played(load_games())
    train, _, test = split(games)
    test = test[test["gameday"] < LIVE_FROM]
    truth = test.set_index("game_id")
    ids = games["game_id"]
    preds = {
        "League average": league_average(games, train).set_axis(ids),
        "Recent team form": team_form(games, train).set_axis(ids),
        "Betting line": betting_line(games).set_axis(ids),
    }
    table = load_features()
    rows = table[table["game_id"].isin(truth.index)]
    names = {"features_only": "Locked, no betting lines", "with_lines": "Locked, all features"}
    for key, model in json.loads(MODEL_PATH.read_text())["versions"].items():
        preds[names[key]] = rows.assign(p=score(model, rows)).pivot(
            index="game_id", columns="side", values="p")

    lines = [f"2026 test: {len(truth)} games, weeks {truth.week.min()}-{truth.week.max()}", ""]
    lines.append(pd.DataFrame({n: evaluate(truth, p) for n, p in preds.items()}).T
                 .round(2).to_string())
    lines += ["", "Points better per team (95% range)"]
    for ours, theirs in (("Locked, no betting lines", "Recent team form"),
                         ("Locked, no betting lines", "Betting line"),
                         ("Locked, all features", "Recent team form"),
                         ("Locked, all features", "Betting line")):
        gain, low, high = gain_range(truth, preds[ours], preds[theirs])
        lines.append(f"  {ours} vs {theirs}: {gain:+.3f} ({low:+.3f} to {high:+.3f})")
    report = "\n".join(lines)
    RESULT_PATH.parent.mkdir(exist_ok=True)
    RESULT_PATH.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
