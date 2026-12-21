# Step 5: Scheme matchups

**Question:** does knowing how an offense performs against the kind of defense
it is about to face improve the score prediction?

**Answer:** not with public data. The features are built and tested, but left
out of the models.

## The data

| Information | Seasons | During the season? |
|---|---|---|
| Shotgun or under center | 1999 on | Yes |
| Box count, pass rushers | 2016 on | Yes |
| Personnel (receivers, tight ends) | 2016-2025 | No, 2026 not published yet |
| Man or zone, coverage shell | 2018-2025 | No, 2026 not published yet |

## The method

Each matchup is **usage x edge**. If a defense plays man 40% of the time, and
an offense gains 0.05 EPA more than its own norm against man, that part adds
0.4 x 0.05.

| Feature | Meaning |
|---|---|
| `off_vs_coverage`, `off_vs_blitz`, `run_vs_box` | Offense against this defense's habits |
| `def_vs_alignment`, `def_vs_personnel` | Defense against this offense's habits |
| `qb_vs_coverage`, `receivers_vs_coverage`, `rushers_vs_box` | The same for players, weighted by recent workload |
| `receivers_quality`, `rushers_quality` | Players' overall level, whatever the scheme |
| `man_rate_faced`, `blitz_rate_faced`, `shotgun_rate`, `three_wr_rate` | Habits compared with the league |
| `league_clash` | How the two styles have fared league-wide |

## Result on 2022-2025

Points per team gained by adding scheme. Negative means worse.

| Model | In-season data only | All scheme data |
|---|---|---|
| Ridge, no betting lines | -0.002 (-0.010 to +0.007) | -0.020 (-0.037 to -0.004) |
| Ridge, all features | -0.002 (-0.009 to +0.005) | -0.020 (-0.035 to -0.005) |
| Trees, no betting lines | -0.008 (-0.017 to +0.000) | -0.012 (-0.030 to +0.005) |
| Trees, all features | +0.000 (-0.002 to +0.002) | -0.000 (-0.008 to +0.008) |

Training on 1999-2021 leaves only four seasons with coverage data, so the test
was repeated with ridge, retraining before each season on everything earlier.
It still did not help: the changes ranged from -0.009 to -0.000.

## Why it did not help

A useful feature has to repeat. This compares odd and even weeks of the same
season, 2016-2021 (1 is fully consistent, 0 is random):

| Split | How often | How well |
|---|---|---|
| Defense, man or zone | +0.83 | -0.01 |
| Offense, man or zone | +0.31 | -0.10 |
| Quarterback, man or zone | +0.28 | -0.03 |
| Receiver, man or zone | +0.32 | -0.07 |
| Offense, blitz or not | +0.33 | +0.03 |
| Runner, light box or not | +0.62 | +0.03 |
| Defense, shotgun or not | +0.23 | +0.16 |

Defenses have real identities. But being unusually good or bad *against* a
scheme mostly does not carry over from one set of games to the next. Half a
season holds few plays of each kind, so luck swamps any true difference.

## Is the code just broken?

`tests/test_scheme.py` creates a fake season in which one offense shreds man
coverage. The team, quarterback and receiver features all pick it up.

## What this does not show

- It does not show that scheme is irrelevant to football. Coaches adjust, and
  the overall numbers already include how well a scheme works.
- Man or zone is a coarse label. Route concepts, disguises and individual
  receiver and cornerback pairings are not tested.
- Head-to-head history between two teams was not used: there are only one or
  two games a year, often with different coaches and players.
- Player workloads come from recent games, so a new injury is not reflected.
