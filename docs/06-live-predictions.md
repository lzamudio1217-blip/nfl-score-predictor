# Step 6: Lock and predict

## Locking

After validation chose the setup, both ridge models were retrained once on
1999-2025 (7,276 games). Every weight is stored in `models/locked.json`, and
the code refuses to train over it. No 2026 result was used for training or for
choosing features.

| Version | Inputs |
|---|---|
| `features_only` | Football features, no betting lines |
| `with_lines` | The same plus the spread and over/under |

## Predicting

```bash
python -m nfl_scores.data                    # newest results, lines and starters
python -m nfl_scores.pbp                     # newest play-by-play
python -m nfl_scores.live predict 2026 17    # saves predictions/2026/week_17.csv
python -m nfl_scores.live grade 2026         # after the games
```

First add a row to `forecasts/2026.csv` for each outdoor game. The code skips
games that have kicked off and never overwrites a saved file.

The model weights stay fixed, but its inputs (form, Elo, quarterback ratings)
keep updating with each week's results. That is normal: those results are
known before the next kickoff.

All times are Pacific. The Week 15 and 16 files first stored UTC times and were
converted on December 21, 2026. Only the two time columns changed.

## Assumptions

- **Weather** is a daily forecast. Its peak gust is halved to estimate normal
  wind. That is a rough rule and was not tuned.
- **Retractable roofs** are assumed closed until announced.
- **Starters and lines** are what the data listed when the predictions were
  made. Validation used closing lines and actual starters, so live results may
  be slightly worse.
- **Week 16** was predicted before the Week 15 Monday game (NE at KC), so the
  inputs for NE at NYJ and SF at KC are one game behind.

## Reading the predictions

Predicted scores sit closer to average than real scores. The model gives the
expected points, not a guess at one exact outcome, and one week is far too few
games to judge it.
