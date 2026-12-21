# Step 3: First model

These results are from before the quarterback features in step 4. The README
has the current scoreboard.

## Two kinds of model

- **Ridge regression** gives each feature a weight and adds them up. The
  "ridge" part keeps weights small, which helps when features overlap.
- **Boosted trees** build many small yes/no trees, each fixing the errors of
  the ones before. They can find patterns that are not straight lines.

Settings were tuned with folds inside 1999-2021, always fitting on earlier
seasons and scoring later ones. Validation seasons were not used for tuning,
and 2026 was not scored.

## Results on 2022-2025

| Prediction | Points off per team | Winner % |
|---|---|---|
| Recent team form | 7.41 | 62.2 |
| Trees, no betting lines | 7.34 | 64.6 |
| **Ridge, no betting lines** | **7.30** | 63.1 |
| Trees, all features | 7.17 | 67.6 |
| **Ridge, all features** | **7.15** | 67.4 |
| Betting line | 7.15 | 67.5 |

## Is it luck?

Resampling the 1,139 games many times gives a range for each gain:

| Comparison | Gain per team | 95% range |
|---|---|---|
| Ridge without lines vs recent form | +0.106 | +0.029 to +0.186 |
| Ridge without lines vs betting line | -0.145 | -0.233 to -0.059 |
| Ridge with all features vs betting line | +0.008 | -0.032 to +0.045 |

The football features beat the baseline. They do not beat the betting line,
and adding them to it gives no measurable improvement.

## Which groups matter?

Each group is removed from the no-betting-lines model in turn. A positive
number means the model got worse without it.

| Removed | Change | 95% range |
|---|---|---|
| Situation (home, rest, travel) | +0.061 | +0.015 to +0.107 |
| Weather | +0.036 | +0.005 to +0.066 |
| Scoring averages | +0.026 | +0.003 to +0.049 |
| Elo | +0.017 | -0.007 to +0.041 |
| Efficiency | +0.016 | +0.001 to +0.031 |
| EPA | -0.002 | -0.027 to +0.022 |

EPA is not useless. It overlaps with Elo, points and yards per play, so the
others cover for it when it is removed.
