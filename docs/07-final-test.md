# Step 7: The one-time 2026 test

The locked models were scored once on the 223 games of 2026 played before live
predictions began (weeks 1-15, without the last Monday game). The test code
was committed before it was run, and it refuses to run again. The raw output
is in `results/2026_test.txt`.

| Prediction | Points off per team | Margin error | Total error | Winner % |
|---|---|---|---|---|
| League average | 8.05 | 10.83 | 11.49 | 52.0 |
| Recent team form | 7.67 | 9.84 | 11.29 | 63.4 |
| Betting line | 7.25 | 9.33 | 10.41 | 67.4 |
| Locked, no betting lines | 7.39 | 9.43 | 10.77 | 66.1 |
| **Locked, all features** | **7.24** | 9.30 | 10.35 | 67.0 |

| Comparison | Gain per team | 95% range |
|---|---|---|
| No betting lines vs recent form | +0.276 | +0.075 to +0.472 |
| No betting lines vs betting line | -0.135 | -0.308 to +0.040 |
| All features vs recent form | +0.423 | +0.172 to +0.658 |
| All features vs betting line | +0.012 | -0.075 to +0.097 |

## What it means

- Both models beat recent form on a season they never saw.
- The all-features model ties the betting line. It does not beat it.
- The version without betting lines trails the line on average, but 223 games
  are too few to be sure of the size of that gap.
- Every prediction missed by more than in 2022-2025, including the league
  average and the betting line, so 2026 scores were harder to predict overall.

## Limits

This test used closing lines, actual starters and recorded weather. The live
predictions in `predictions/` use only what was available beforehand, so they
are the stricter test.

The 2026 games are now used up as a test. If the model changes after seeing
this, it needs new games, such as the 2027 season, for a fair check.
